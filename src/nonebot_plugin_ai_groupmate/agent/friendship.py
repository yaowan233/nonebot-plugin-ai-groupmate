"""OneBot friend invitations. Only a confirmed friendship can resume a private send."""

import uuid
from types import SimpleNamespace
from typing import Any, cast
from datetime import datetime, timezone, timedelta

from nonebot import logger, get_bots
from sqlalchemy import CursorResult, or_, delete, select, update
from sqlalchemy.exc import IntegrityError
from nonebot.adapters import Bot, Event
from nonebot.exception import ActionFailed, ApiNotAvailable
from nonebot_plugin_orm import get_session
from nonebot_plugin_uninfo import SceneType
from nonebot_plugin_alconna import UniMessage
from nonebot_plugin_uninfo.params import get_interface

from ..model import ChatHistory, AgentTaskRecord, FriendInvitation
from .delivery import OutboundIdentity, finalize_delivery, track_group_sends
from ..reply_guard import is_request_active
from .agent_events import Outcome, EventInput, EventHandler, confirm_event, receive_event, register_event_handler
from .task_privacy import TaskAudience
from .tool_results import tool_failure, tool_skipped, tool_success, parse_tool_result
from ..participation import group_delivery_allowed
from .social_context import relationship_context
from ..runtime_config import get_runtime_config
from .private_routing import private_sender
from ..scheduled_tasks import utcnow
from ..message_metadata import is_reliable_platform_id

ACTIVE = ("waiting", "approved")
PLATFORM = "OneBot V11"


async def _transition(row: FriendInvitation, expected: str, status: str, *, clear: bool = False) -> bool:
    """Compare and swap before each external effect. A crashed send is never replayed."""
    async with get_session() as db:
        result = await db.execute(update(FriendInvitation).where(
            FriendInvitation.sender_id == row.sender_id, FriendInvitation.recipient == row.recipient,
            FriendInvitation.token == row.token, FriendInvitation.status == expected,
            FriendInvitation.expires_at > utcnow(),
        ).values(status=status, **({"payload": {}} if clear else {})))
        await db.commit()
        return cast(CursorResult[Any], result).rowcount == 1


async def cancel_invitations(host_id: str, origin: str, actor: str, *, recipient: str | None = None) -> bool:
    query = update(FriendInvitation).where(
        FriendInvitation.host_id == host_id, FriendInvitation.origin == origin,
        or_(FriendInvitation.requester == actor, FriendInvitation.recipient == actor),
        FriendInvitation.status.in_((*ACTIVE, "inviting", "approving")),
    )
    if recipient is not None:
        query = query.where(FriendInvitation.recipient == recipient)
    async with get_session() as db:
        result = await db.execute(query.values(status="cancelled", payload={}))
        await db.commit()
        return cast(CursorResult[Any], result).rowcount > 0


async def _task_version(row: FriendInvitation) -> int | None:
    if not row.task_name:
        return 0
    async with get_session() as db:
        task = await db.get(AgentTaskRecord, (row.host_id, row.origin, row.private, row.task_name))
        if task and not task.completed and (task.round_state or {}).get("status") != "void":
            return task.version
    return None


async def _public_invitation(host: Bot, row: FriendInvitation, text: str, bot_name: str) -> str:
    text = (text.strip() or "愿意单独聊的话，加我一下吧") + f"（QQ {row.sender_id}）"
    with track_group_sends(row.group_id) as senders:
        result = await Bot.call_api(host, "send_group_msg", group_id=int(row.group_id), message=[
            {"type": "at", "data": {"qq": row.recipient}}, {"type": "text", "data": {"text": " " + text}},
        ])
    receipt = await finalize_delivery(
        None, row.group_id, SimpleNamespace(bot=host, msg_ids=[result]), session_factory=get_session, senders=senders,
        outbound_identity=OutboundIdentity(PLATFORM, "group", row.host_id, bot_name),
        outbound_message=UniMessage.at(row.recipient).text(" " + text),
        record=lambda mid: [ChatHistory(session_id=row.group_id, user_id=bot_name, user_name=bot_name,
                                         content_type="bot", content=f"id: {mid}\n@{row.recipient} {text}")],
    )
    if not is_reliable_platform_id(receipt.message_id):
        raise ValueError("No invitation receipt")
    return receipt.message_id


async def invite(host: Bot, group: str, origin: str, private: bool, requester: str, target: str, bot_name: str,
                 native: bool, comment: str, invitation_text: str, pending: dict | None, request_id: str | None) -> str:
    host_id = str(host.self_id)
    if private and not native:
        return tool_failure("friend_request_unsupported", "协议不支持主动申请，私聊中不会代发公开邀约。请在共同群确认。")
    if not native:
        if len(invitation_text) > 120 or not group_delivery_allowed(group):
            return tool_skipped("invitation_unavailable", "暂时不能向群内发送这条邀请。")
        if blocked := await TaskAudience(host_id, group, False).check(invitation_text, group, False):
            return blocked
    if pending and pending["group"] != group:
        return tool_failure("origin_mismatch", "这次私聊的共同群不一致。")
    payload = pending["args"] if pending else {}
    name = payload.get("task_name", "")
    try:
        friend, problem = await private_sender(host, origin, private, name, target)
    except Exception:
        return tool_failure("friend_route_unavailable", "好友关系暂时无法核实。")
    if friend:
        return tool_skipped("already_friends", "已有可用的好友账号，可直接私聊。")
    info = parse_tool_result(problem or "") or {}
    if info.get("reason_code") != "friend_required":
        return problem or tool_failure("friend_route_unavailable", "不能确认好友状态。")
    sender = info["data"]["sender_bot_id"]
    account = get_bots().get(sender)
    if account is None or account.adapter is not host.adapter or (pending and pending["sender_id"] != sender):
        return tool_failure("account_changed", "账号状态变化，请重新确认。")
    if native and sender != host_id:
        return tool_failure("account_changed", "指定的私聊账号无法核实这个共同群，不发申请。")
    now = utcnow()
    row = FriendInvitation(sender_id=sender, recipient=target, token=uuid.uuid4().hex, host_id=host_id,
                           group_id=group, origin=origin, private=private, requester=requester,
                           task_name=name, payload=payload, created_at=now, expires_at=now + timedelta(hours=24),
                           status="inviting")
    version = await _task_version(row)
    if version is None:
        return tool_skipped("stale_task", "原任务不存在或已经结束。")
    row.version = version
    async with get_session() as db:
        await db.execute(delete(FriendInvitation).where(
            FriendInvitation.sender_id == sender, FriendInvitation.recipient == target, FriendInvitation.expires_at <= now,
        ))
        db.add(row)
        try:
            await db.flush()
            db.expunge(row)
            await db.commit()
        except IntegrityError:
            await db.rollback()
            return tool_skipped("already_invited", "最近已有邀约或已经结束，不重复打扰。")
    if (request_id and not await is_request_active(origin, request_id)) or not get_runtime_config().proactive_friend_request:
        await _transition(row, "inviting", "cancelled", clear=True)
        return tool_skipped("request_expired", "请求已结束。")
    try:
        data = {"sender_bot_id": sender, "pending_delivery": bool(payload)}
        if native:
            result = await Bot.call_api(account, "add_friend", group_id=int(group), user_id=int(target), comment=comment[:100])
            if result is False:
                await _transition(row, "inviting", "rejected", clear=True)
                return tool_failure("friend_request_rejected", "协议拒绝了申请。")
        else:
            data["message_id"] = await _public_invitation(host, row, invitation_text, bot_name)
    except (ActionFailed, ApiNotAvailable):
        await _transition(row, "inviting", "rejected", clear=True)
        return tool_failure("friend_request_rejected", "协议未受理邀约。")
    except Exception as exc:
        await _transition(row, "inviting", "unknown", clear=True)
        logger.warning(f"[好友邀约] 发送未确认 error_type={type(exc).__name__}")
        return tool_failure("friend_request_unconfirmed", "邀约回执不明，不要重试。", delivery_state="unknown")
    if not await _transition(row, "inviting", "waiting"):
        return tool_skipped("invitation_cancelled", "已停止等待。")
    return tool_success("friend_request_submitted" if native else "friend_invited",
                        "已发出一次邀约，等待本人确认。不要重复发消息或声称已经是好友。", data=data, delivery_state="completed")


async def _resume(row: FriendInvitation, sender: Bot, flag: str = "", friends: set[str] | None = None) -> None:
    from .private_tools import create_private_message_tool

    config = get_runtime_config()
    if not config.proactive_friend_request or (row.payload and not config.proactive_private_message):
        await _transition(row, row.status, "cancelled", clear=True)
        return
    host = get_bots().get(row.host_id)
    if (host is None or sender.adapter is not host.adapter or str(sender.self_id) != row.sender_id
            or sender.adapter.get_name() != PLATFORM or row.recipient in get_bots()):
        return
    if not flag and (friends is None or row.recipient not in friends):
        return
    if await _task_version(row) != row.version:
        await _transition(row, row.status, "cancelled", clear=True)
        return
    interface = get_interface(host)
    if interface is None:
        return
    members = await interface.get_members(SceneType.GROUP, row.group_id)
    if not {row.requester, row.recipient} <= {str(m.id) for m in members}:
        await _transition(row, row.status, "cancelled", clear=True)
        return
    if flag:
        if row.status != "waiting" or not await _transition(row, "waiting", "approving"):
            return
        try:
            result = await Bot.call_api(sender, "set_friend_add_request", flag=flag, approve=True)
        except (ActionFailed, ApiNotAvailable):
            result = False
        except Exception:
            await _transition(row, "approving", "unknown", clear=True)
            return
        if result is False:
            await _transition(row, "approving", "rejected", clear=True)
            return
        await _transition(row, "approving", "approved")
        return
    if not row.payload:
        await _transition(row, row.status, "confirmed")
        return
    if not await _transition(row, row.status, "sending", clear=True):
        return
    status = "unknown"
    try:
        async with get_session() as db:
            send = create_private_message_tool(
                db, row.origin, None, interface, bot_id=row.host_id, bot=host, bot_name=config.bot_name,
                requester=row.requester, is_private=row.private, group_members=members, platform=PLATFORM,
                confirmed_sender=sender, expected_version=row.version,
            )
            result = parse_tool_result(await send.ainvoke(row.payload)) or {}
            if result.get("ok"):
                status = "delivered"
            elif result.get("delivery_state") != "unknown":
                status = "stopped"
    finally:
        await _transition(row, "sending", status, clear=True)
        logger.info(f"[好友邀约] 续办结果 status={status}")


async def _friends(sender: Bot) -> set[str] | None:
    result = await sender.call_api("get_friend_list")
    if not isinstance(result, list) or not all(
        isinstance(i, dict) and str(i.get("user_id", "")).isascii() and str(i.get("user_id", "")).isdecimal() for i in result
    ):
        return None
    return {str(i["user_id"]) for i in result}


async def _has_invitation(actor: str) -> bool:
    # A request sent to another account must not bypass a cancelled or pinned invitation.
    async with get_session() as db:
        return await db.scalar(select(FriendInvitation.token).where(
            FriendInvitation.recipient == actor, FriendInvitation.expires_at > utcnow(),
        ).limit(1)) is not None


async def _describe_request(bot: Bot, event: EventInput) -> dict | None:
    if await _has_invitation(event.actor_id):
        return None
    return {
        "申请人的自述（未经核实）": event.payload["comment"],
        "与对方的交集": await relationship_context(bot, event.actor_id, get_interface(bot)),
    }


async def _answer_request(bot: Bot, event: EventInput, action: str) -> Outcome:
    if action not in {"accept", "decline"}:
        return "cancelled"
    try:
        friends = await _friends(bot)
    except Exception:
        return "cancelled"
    config = get_runtime_config()
    if (friends is None or event.actor_id in friends or event.actor_id in get_bots() or await _has_invitation(event.actor_id)
            or not config.proactive_friend_request or not config.agent_event_decisions_enabled
            or get_bots().get(str(bot.self_id)) is not bot or event.occurred_at + timedelta(days=1) <= utcnow()):
        return "cancelled"
    try:
        result = await Bot.call_api(bot, "set_friend_add_request", flag=event.payload["flag"], approve=action == "accept")
    except (ActionFailed, ApiNotAvailable):
        return "failed"
    return "failed" if result is False else "submitted"


register_event_handler(EventHandler(
    platform=PLATFORM, kind="friend_request",
    description=("有人主动申请与你成为好友，之前没有约定。考虑你想与对方建立怎样的关系。"
                 "熟悉不等于必须答应，陌生也不等于必须拒绝。"),
    actions={"accept": "同意这次好友申请，允许对方与你私聊", "decline": "拒绝这次好友申请"},
    describe=_describe_request, apply=_answer_request, enabled=lambda: get_runtime_config().proactive_friend_request,
))


async def handle_friend_event(bot: Bot, event: Event) -> None:
    from nonebot.adapters.onebot.v11 import FriendRequestEvent, FriendAddNoticeEvent

    if (not isinstance(event, (FriendRequestEvent, FriendAddNoticeEvent)) or str(event.self_id) != str(bot.self_id)
            or bot.adapter.get_name() != PLATFORM or event.user_id <= 0 or str(event.user_id) in get_bots()):
        return
    if isinstance(event, FriendRequestEvent) and (not event.flag.strip() or len(event.flag) > 1024):
        return
    async with get_session() as db:
        row = await db.get(FriendInvitation, (str(bot.self_id), str(event.user_id)))
        if row is not None:
            if (row.status not in ACTIVE or row.expires_at <= utcnow()
                    or event.time < int(row.created_at.replace(tzinfo=timezone.utc).timestamp())):
                return
            db.expunge(row)
    if row is None:
        try:
            occurred_at = datetime.fromtimestamp(event.time, timezone.utc).replace(tzinfo=None)
        except (ValueError, OverflowError, OSError):
            return
        actor = str(event.user_id)
        if isinstance(event, FriendRequestEvent):
            await receive_event(
                bot, kind="friend_request", actor_id=actor, source_key=actor, occurred_at=occurred_at,
                payload={"flag": event.flag, "comment": (event.comment or "")[:500]},
            )
        else:
            async def verified() -> bool:
                return actor in (await _friends(bot) or set())

            await confirm_event(bot, kind="friend_request", actor_id=actor, source_key=actor,
                                action="accept", observed_at=occurred_at, verify=verified)
        return
    if isinstance(event, FriendRequestEvent):
        await _resume(row, bot, flag=event.flag)
    else:
        await _resume(row, bot, friends=await _friends(bot))


async def poll_invitations() -> None:
    """Recover missed notices without retrying a request, approval or private message."""
    now = utcnow()
    online = get_bots()
    async with get_session() as db:
        await db.execute(delete(FriendInvitation).where(FriendInvitation.expires_at <= now))
        waiting = (await db.scalars(select(FriendInvitation).where(
            FriendInvitation.sender_id.in_(online.keys()), FriendInvitation.status.in_(ACTIVE),
        ))).all()
        db.expunge_all()
        await db.commit()
    checked: dict[str, set[str] | None] = {}
    for row in waiting:
        try:
            sender = online[row.sender_id]
            if row.sender_id not in checked:
                checked[row.sender_id] = set()
                checked[row.sender_id] = await _friends(sender)
            await _resume(row, sender, friends=checked[row.sender_id])
        except Exception as exc:
            logger.warning(f"[好友邀约] 核对失败 error_type={type(exc).__name__}")
