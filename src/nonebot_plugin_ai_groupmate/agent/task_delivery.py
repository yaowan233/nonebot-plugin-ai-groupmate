import re
import json
import hashlib
from uuid import uuid4
from typing import cast
from datetime import datetime, timezone
from dataclasses import dataclass

from sqlalchemy import case, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.engine import CursorResult
from nonebot_plugin_orm import get_session

from ..model import BrainTask, BrainWait, BrainAction, TaskDelivery, AgentTaskRecord
from .task_privacy import register_items
from .tool_results import tool_failure, tool_skipped
from ..brain.actions import confirm, start_attempt
from ..task_disclosure import labeled_items


@dataclass
class TaskBinding:
    """Last task explicitly opened or saved in this Agent invocation."""

    name: str = ""


@dataclass(frozen=True)
class Attempt:
    id: str
    token: str


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


async def new_attempt(db, target, kind, platform, content):
    now = utcnow()
    attempt = Attempt(uuid4().hex, uuid4().hex)
    db.add(
        BrainAction(
            action_id=attempt.id,
            task_id=None,
            logical_step=kind,
            effect_slot="message",
            platform=platform,
            target_scene=target,
            content=content,
            status="prepared",
            created_at=now,
            updated_at=now,
        )
    )
    await db.flush()
    if not await start_attempt(db, attempt.id, send_token=attempt.token, now=now):
        raise RuntimeError("Could not claim new action")
    return attempt


async def settle(db, attempt, state, message_id=None):
    if state == "sent":
        if not await confirm(db, attempt.id, send_token=attempt.token, message_id=message_id, now=utcnow()):
            raise RuntimeError("Receipt did not match the sending attempt")
    else:
        await db.execute(
            update(BrainAction)
            .where(
                BrainAction.action_id == attempt.id,
                BrainAction.claim_token == attempt.token,
                BrainAction.status.in_(("sending", "delivery_unknown")),
            )
            .values(status=state, lease_until=None, updated_at=utcnow())
        )


def _scope(bot_id, origin, private):
    return (
        TaskDelivery.bot_id == bot_id,
        TaskDelivery.origin == origin,
        TaskDelivery.private_origin == private,
    )


def _receipt(row):
    return {
        "delivery_id": row.id,
        "recipient": row.recipient,
        "destination_kind": row.destination_kind,
        "sender_bot_id": row.sender_bot_id,
        "state": row.state,
        "message_id": row.message_id,
        "reply_state": row.reply_state,
        "feedback": row.feedback,
        "feedback_delivery_id": row.relay_id,
    }


async def receipts(db, bot_id, origin, private, name):
    rows = await db.scalars(
        select(TaskDelivery)
        .where(*_scope(bot_id, origin, private), TaskDelivery.task_name == name)
        .order_by(TaskDelivery.created_at)
    )
    results = [_receipt(row) for row in rows]
    if not private:
        group_steps = await db.execute(
            select(BrainTask, BrainAction, BrainWait)
            .select_from(BrainTask)
            .outerjoin(BrainAction, BrainTask.task_id == BrainAction.task_id)
            .outerjoin(BrainWait, BrainWait.task_id == BrainTask.task_id)
            .where(BrainTask.bot_id == bot_id, BrainTask.source_scene == origin, BrainTask.record_name == name)
            .order_by(BrainAction.created_at)
        )
        for task, action, wait in group_steps:
            if action is None:
                results.append(
                    {
                        "task_id": task.task_id,
                        "delivery_id": None,
                        "destination_kind": "group",
                        "recipient": task.requested_target,
                        "state": task.status,
                        "reply_state": "none",
                    }
                )
                continue
            results.append(
                {
                    "delivery_id": action.action_id,
                    "destination_kind": "group",
                    "recipient": action.target_scene,
                    "step": action.logical_step,
                    "state": {"confirmed": "sent", "sending": "unknown", "delivery_unknown": "unknown"}.get(
                        action.status, action.status
                    ),
                    "reply_state": wait.status if wait and action.logical_step == "ask" else "none",
                    "feedback": action.content
                    if action.logical_step == "return" and action.status == "confirmed"
                    else None,
                }
            )
    return results


async def locked_task_record(db, bot_id, origin, private, name):
    # SQLite ignores SELECT FOR UPDATE. Both supported backends serialize this no-op write.
    await db.execute(
        update(AgentTaskRecord)
        .where(
            AgentTaskRecord.bot_id == bot_id,
            AgentTaskRecord.session_id == origin,
            AgentTaskRecord.is_private == private,
            AgentTaskRecord.name == name,
        )
        .values(version=AgentTaskRecord.version)
    )
    return await db.get(AgentTaskRecord, (bot_id, origin, private, name), populate_existing=True)


async def _check_open_delivery(db, bot_id, origin, private, name, material_step):
    row = await locked_task_record(db, bot_id, origin, private, name)
    if not row:
        return tool_failure("missing_task", "请先读取或创建本会话的对应任务。")
    if row.round_state and row.round_state["status"] == "void":
        return tool_failure("round_closed", "该轮已作废，请读回最新轮次。")
    if material_step and (not row.round_state or row.round_state["status"] not in {"active", "showdown"}):
        return tool_failure("round_closed", "该轮已结束，请读回最新轮次。")
    return None


async def reserve(
    bot_id,
    origin,
    private,
    name,
    recipient,
    topic,
    request_id,
    after,
    standalone,
    content,
    *,
    platform="unknown",
    kind="private",
    sender_bot_id=None,
    material_step="",
    expected_version=None,
):
    """Commit the claim before transport I/O. A crash leaves delivery unknown."""
    scope = (*_scope(bot_id, origin, private), TaskDelivery.destination_kind == kind)
    async with get_session() as db:
        if name:
            blocked = await _check_open_delivery(db, bot_id, origin, private, name, material_step)
            if blocked:
                return None, blocked
            if expected_version is not None:
                task = await db.get(AgentTaskRecord, (bot_id, origin, private, name))
                if not task or task.completed or task.version != expected_version:
                    return None, tool_skipped("stale_task", "原任务已经变化，本次不再投递。")
        else:
            prior = await db.scalar(
                select(TaskDelivery.id)
                .where(*scope, TaskDelivery.recipient == recipient, TaskDelivery.state == "unknown")
                .limit(1)
            )
            if prior:
                return None, tool_skipped("unconfirmed_delivery", "已有回执不明的投递，请先核实，不要重发。")
            if not standalone:
                active = select(AgentTaskRecord.name).where(
                    AgentTaskRecord.bot_id == bot_id,
                    AgentTaskRecord.session_id == origin,
                    AgentTaskRecord.is_private == private,
                    AgentTaskRecord.completed.is_(False),
                )
                prior_name = await db.scalar(
                    select(TaskDelivery.task_name)
                    .where(*scope, TaskDelivery.recipient == recipient, TaskDelivery.task_name.in_(active))
                    .limit(1)
                )
                if prior_name:
                    return None, tool_failure(
                        "task_selection_required",
                        f"该成员已有任务投递「{prior_name}」。续办时读取该任务的回执；独立的新消息可指定 standalone。",
                        retryable=True,
                    )
        if after:
            parent = await db.get(TaskDelivery, after)
            if not parent or (
                parent.bot_id,
                parent.origin,
                parent.private_origin,
                parent.task_name,
                parent.recipient,
                parent.destination_kind,
                parent.state,
            ) != (bot_id, origin, private, name, recipient, kind, "sent"):
                return None, tool_failure(
                    "invalid_predecessor", "后续联络必须引用同一任务、同一收件人已确认送达的前一条回执。"
                )
        step = ["task", name, after] if name else ["message", request_id or uuid4().hex, content]
        if material_step:
            step = ["allocation", name, material_step]
        if kind != "private":
            step = [kind, step]
        key = hashlib.sha256(json.dumps([bot_id, origin, private, recipient, step]).encode()).hexdigest()
        if name and kind == "private" and not material_step:
            await register_items(db, bot_id, origin, private, name, labeled_items(recipient, content))
        attempt = await new_attempt(db, recipient, kind, platform, content)
        db.add(
            TaskDelivery(
                id=attempt.id,
                operation_key=key,
                bot_id=bot_id,
                sender_bot_id=sender_bot_id or bot_id,
                origin=origin,
                private_origin=private,
                task_name=name,
                recipient=recipient,
                topic=topic,
                destination_kind=kind,
                reply_state="waiting" if topic and not private else "none",
            )
        )
        try:
            await db.commit()
            return attempt, None
        except IntegrityError:
            await db.rollback()
            row = await db.scalar(select(TaskDelivery).where(TaskDelivery.operation_key == key))
            if row is None:
                raise
            if row.state == "rejected" and row.sender_bot_id == (sender_bot_id or bot_id):
                if name:
                    blocked = await _check_open_delivery(db, bot_id, origin, private, name, material_step)
                    if blocked:
                        return None, blocked
                retry = Attempt(row.id, uuid4().hex)
                claimed = await start_attempt(db, retry.id, send_token=retry.token, now=utcnow(), retry_rejected=True)
                if claimed:
                    await db.execute(
                        update(BrainAction)
                        .where(BrainAction.action_id == retry.id)
                        .values(content=content, platform=platform)
                    )
                await db.commit()
                if claimed:
                    return retry, None
                await db.refresh(row)
            return None, tool_skipped(
                "delivery_already_attempted",
                "这一步已尝试。sent 表示已送达，unknown 表示回执不明、须核实；继续其他未尝试的成员。",
                data=_receipt(row),
            )


async def set_delivery_state(attempt, state, message_id=None):
    async with get_session() as db:
        await settle(db, attempt, state, message_id)
        await db.commit()


async def _pending(db, bot_id, user_id):
    return list(
        (
            await db.scalars(
                select(TaskDelivery)
                .where(
                    TaskDelivery.sender_bot_id == bot_id,
                    TaskDelivery.recipient == user_id,
                    TaskDelivery.private_origin.is_(False),
                    TaskDelivery.destination_kind == "private",
                    TaskDelivery.reply_state == "waiting",
                    TaskDelivery.state != "rejected",
                )
                .order_by(TaskDelivery.created_at)
            )
        ).all()
    )


def _choices(rows):
    return [{"group_id": r.origin, "topic": r.topic, "reference": "#" + r.id[:8]} for r in rows]


async def inbox_context(db, bot_id, user_id, text="", quoted=None):
    rows = await _pending(db, bot_id, user_id)
    if not rows:
        return ""
    choices = json.dumps(_choices(rows), ensure_ascii=False)
    selected = _select_reply(rows, text, quoted)
    if await _closed_quote(db, bot_id, user_id, quoted, rows):
        return f"待回传询问：{choices}。用户引用的旧询问已处理，请勿将该答复转给其他事项。"
    if len(selected) == 1:
        return f"待回传询问：{choices}。若用户正在答复，本条对应群 {selected[0].origin} 的「{selected[0].topic}」，直接回传该事项的答复，其他事项保留待答。"
    return f"待回传询问：{choices}。本条未确定唯一去向，只在私聊问清楚，禁止广播。"


async def _closed_quote(db, bot_id, user_id, quoted, rows):
    if not quoted or any(r.message_id == quoted for r in rows):
        return False
    return await db.scalar(
        select(TaskDelivery.id)
        .where(
            TaskDelivery.sender_bot_id == bot_id,
            TaskDelivery.recipient == user_id,
            TaskDelivery.private_origin.is_(False),
            TaskDelivery.destination_kind == "private",
            TaskDelivery.message_id == quoted,
            TaskDelivery.reply_state.in_(("answered", "relaying")),
        )
        .limit(1)
    )


def _select_reply(rows, text, quoted):
    if quoted:
        matches = [r for r in rows if r.message_id == quoted]
        if matches:
            return matches
    refs = [r for r in rows if "#" + r.id[:8] in text]
    if refs:
        return refs
    groups = [r for r in rows if re.search(r"(?<!\d)" + re.escape(r.origin) + r"(?!\d)", text)]
    candidates = groups or rows
    if len(candidates) <= 1:
        return candidates
    # An explicit clarification can mention another, still undecided topic in a later clause.
    selection = re.search(r"(?:说的是|指的是|回复给|发给)\s*([^。！？；，,\n]+)", text)
    evidence = (selection[1] if selection else text).strip()
    if re.search(r"还是|或者|不确定|没定|不是", evidence):
        return []
    matches = [r for r in candidates if r.topic and r.topic in evidence]
    if matches:
        return matches
    if len(evidence) >= 2 and not re.fullmatch(r"[\d零一二两三四五六七八九十半点时分:：]+", evidence):
        return [r for r in candidates if evidence in r.topic]
    return []


async def claim_reply(
    bot_id, recipient, group, text, quoted, event_id, feedback, explicit_destination=False, platform="unknown", verify_route=None
):
    async with get_session() as db:
        if event_id and await db.scalar(
            select(TaskDelivery.id)
            .where(
                TaskDelivery.sender_bot_id == bot_id,
                TaskDelivery.recipient == recipient,
                TaskDelivery.reply_event == event_id,
            )
            .limit(1)
        ):
            return None, tool_skipped("reply_already_routed", "这条私聊反馈已经处理，请勿再次转发。")
        rows = await _pending(db, bot_id, recipient)
        if await _closed_quote(db, bot_id, recipient, quoted, rows):
            return None, tool_skipped("reply_already_routed", "引用的询问已处理，请勿再次转发。")
        if not any(r.origin == group for r in rows) and await db.scalar(
            select(TaskDelivery.id)
            .where(
                TaskDelivery.sender_bot_id == bot_id,
                TaskDelivery.recipient == recipient,
                TaskDelivery.origin == group,
                TaskDelivery.reply_state == "relaying",
            )
            .limit(1)
        ):
            return None, tool_skipped("feedback_unconfirmed", "该群上次反馈的投递结果待核实，请勿重复转发。")
        if not rows:
            return None, None
        if not any(r.origin == group for r in rows) and (
            explicit_destination or re.search(r"(?<!\d)" + re.escape(group) + r"(?!\d)", text)
        ):
            return None, None  # Independent instruction with an explicit destination.
        matches = _select_reply(rows, text, quoted)
        if len(matches) != 1 or matches[0].origin != group:
            return None, tool_failure(
                "ambiguous_reply",
                "未转发。请在私聊询问对应主题、编号或让用户引用原消息。",
                data={"choices": _choices(rows)},
            )
        row = matches[0]
        ticket = row.id
        if verify_route is not None and (blocked := await verify_route(row.bot_id)):
            return None, blocked
        try:
            attempt = await new_attempt(db, group, "group_feedback", platform, feedback)
            result = await db.execute(
                update(TaskDelivery)
                .where(TaskDelivery.id == ticket, TaskDelivery.reply_state == "waiting")
                .values(relay_id=attempt.id, reply_state="relaying", reply_event=event_id or None, feedback=feedback)
            )
            if cast(CursorResult, result).rowcount != 1:
                await db.rollback()
                return None, tool_skipped("reply_claimed", "这一反馈已在处理，请勿重复发送。")
            await db.commit()
        except IntegrityError:
            await db.rollback()
            if not event_id or not await db.scalar(
                select(TaskDelivery.id)
                .where(
                    TaskDelivery.sender_bot_id == bot_id,
                    TaskDelivery.recipient == recipient,
                    TaskDelivery.reply_event == event_id,
                )
                .limit(1)
            ):
                raise
            return None, tool_skipped("reply_already_routed", "该回复已由另一个请求处理。")
        return (ticket, attempt), None


async def release_rejected_reply(claim):
    ticket, attempt = claim
    async with get_session() as db:
        await settle(db, attempt, "rejected")
        await db.execute(
            update(TaskDelivery)
            .where(
                TaskDelivery.id == ticket, TaskDelivery.relay_id == attempt.id, TaskDelivery.reply_state == "relaying"
            )
            .values(reply_state="waiting", reply_event=None, feedback=None)
        )
        await db.commit()


async def finish_reply(claim, message_id):
    ticket, attempt = claim
    async with get_session() as db:
        await settle(db, attempt, "sent", message_id)
        row = await db.get(TaskDelivery, ticket)
        claimed = await db.execute(
            update(TaskDelivery)
            .where(
                TaskDelivery.id == ticket, TaskDelivery.relay_id == attempt.id, TaskDelivery.reply_state == "relaying"
            )
            .values(reply_state="answered")
        )
        if cast(CursorResult, claimed).rowcount and row is not None and row.task_name:
            await append_feedback(
                db, row.bot_id, row.origin, row.private_origin, row.task_name, row.recipient, row.feedback
            )
        await db.commit()


async def append_feedback(db, bot_id, origin, private, name, recipient, feedback):
    # Keep the origin's optimistic revision current even when the notes are full.
    # Complete feedback remains available from the receipt without truncation.
    suffix = f"\n【已回传反馈】{recipient}：{feedback}"
    await db.execute(
        update(AgentTaskRecord)
        .where(
            AgentTaskRecord.bot_id == bot_id,
            AgentTaskRecord.session_id == origin,
            AgentTaskRecord.is_private == private,
            AgentTaskRecord.name == name,
        )
        .values(
            notes=case(
                (
                    func.length(AgentTaskRecord.notes) + len(suffix) <= 3200,
                    AgentTaskRecord.notes + suffix,
                ),
                else_=AgentTaskRecord.notes,
            ),
            version=AgentTaskRecord.version + 1,
            updated_at=datetime.now(),
        )
    )
