import re
from functools import wraps

from sqlalchemy import or_, and_, null, select
from nonebot.log import logger
from sqlalchemy.exc import IntegrityError
from nonebot_plugin_orm import get_session
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.dialects.postgresql import insert as pg_insert

from ..model import TaskDelivery, AgentTaskRecord, TaskPrivateItem
from .tool_results import parse_tool_result, tool_failure
from ..message_metadata import is_reliable_platform_id
from ..task_disclosure import ROUND_REF, ESCROW
from ..task_disclosure import matches, canonical, declaration, card_pattern


async def register_items(db, bot_id, origin, private, name, items):
    for item in items:
        values = declaration(bot_id, origin, private, name, item)
        values["verify_at_end"] = item.verification_allowed
        dialect = db.get_bind().dialect.name
        insert = {"sqlite": sqlite_insert, "postgresql": pg_insert}.get(dialect)
        if insert:
            # Repeated sends or saves cannot broaden a previously declared audience.
            await db.execute(insert(TaskPrivateItem).values(**values).on_conflict_do_nothing(index_elements=["id"]))
        elif not await db.get(TaskPrivateItem, values["id"]):
            try:
                async with db.begin_nested():
                    db.add(TaskPrivateItem(**values))
                    await db.flush()
            except IntegrityError:
                if not await db.get(TaskPrivateItem, values["id"]):
                    raise


# Treat malformed and incomplete references as reserved syntax too. Only a stored key can resolve.
REFERENCE = re.compile(r"⟦[^⟦⟧]*⟧|[⟦⟧]")


async def task_items(db, bot, origin, private, name):
    return list(
        await db.scalars(
            select(TaskPrivateItem)
            .where(
                TaskPrivateItem.bot_id == bot,
                TaskPrivateItem.origin == origin,
                TaskPrivateItem.private_origin == private,
                TaskPrivateItem.task_name == name,
            )
            .order_by(TaskPrivateItem.recipient, TaskPrivateItem.id)
        )
    )


def item_reference(item):
    return f"⟦{item.id[:16]}⟧"


def hide_items(text, items):
    # A single replacement pass avoids treating a generated reference as more input.
    mapping = {}
    for item in items:
        mapping.setdefault(item.value if card_pattern(item.value) else item.literal.casefold(), item_reference(item))
    if not mapping:
        return text
    variants = []
    for value in sorted(mapping, key=len, reverse=True):
        card = card_pattern(value)
        if card:
            variants.append(card)
            continue
        escaped = re.escape(value)
        variants.append(
            r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])" if value.isascii() and value.isalnum() else escaped
        )
    return re.sub(
        "|".join(variants),
        lambda m: mapping.get(m[0].casefold()) or mapping.get(canonical(m[0]), "[保密]"),
        text,
        flags=re.I,
    )


def expand_items(text, items, recipient=None):
    allowed = {i.literal for i in items if recipient is None or i.recipient == recipient}
    available = {item_reference(i): i.literal for i in items if i.literal in allowed}
    try:
        return REFERENCE.sub(lambda m: available[m[0]], text)
    except KeyError:
        raise ValueError("请用 read_task_record 读取本任务的真实引用，按原收件人重试；请勿自行编写引用。") from None


class TaskAudience:
    def __init__(self, bot_id, session_id, is_private):
        self.bot_id = bot_id
        self.session_id = session_id
        self.is_private = is_private

    async def check(self, content, destination, private, *, material_pool=None):
        text = canonical(content)
        if REFERENCE.search(text):
            return tool_failure(
                "task_content_private",
                "保密引用只能用于该成员的任务私信。请改用公开进度。",
                retryable=True,
                delivery_state="not_attempted",
            )
        if not text.strip():
            return None
        item = TaskPrivateItem
        scope = and_(item.origin == self.session_id, item.private_origin == self.is_private)
        if self.is_private:
            scope = or_(scope, item.recipient == self.session_id)
        scope = and_(item.bot_id == self.bot_id, scope)
        if self.is_private:
            # Replies on a sibling account inherit the original task's disclosure rules.
            routed = select(TaskDelivery.id).where(
                TaskDelivery.sender_bot_id == self.bot_id, TaskDelivery.recipient == self.session_id,
                TaskDelivery.destination_kind == "private", TaskDelivery.bot_id == item.bot_id,
                TaskDelivery.origin == item.origin, TaskDelivery.private_origin == item.private_origin,
                TaskDelivery.task_name == item.task_name,
            ).exists()
            scope = or_(scope, routed)
        query = (
            select(item, AgentTaskRecord.completed, AgentTaskRecord.round_state["pool_id"].as_string() if material_pool else null())
            .outerjoin(
                AgentTaskRecord,
                and_(
                    AgentTaskRecord.bot_id == item.bot_id,
                    AgentTaskRecord.session_id == item.origin,
                    AgentTaskRecord.is_private == item.private_origin,
                    AgentTaskRecord.name == item.task_name,
                ),
            )
            .where(scope)
        )
        try:
            async with get_session() as db:
                rows = (await db.execute(query)).all()
        except Exception as error:
            logger.warning(f"任务可见范围读取失败 error_type={type(error).__name__}")
            return tool_failure(
                "task_audience_unavailable",
                "暂时无法核实任务公开范围，请稍后重试。",
                retryable=True,
                delivery_state="not_attempted",
            )

        permissions = {}
        for rule, completed, pool_id in rows:
            # Exempt only scoped allocations drawn from the very same public candidate pool.
            if (material_pool and rule.recipient == ESCROW and pool_id == material_pool
                    and (rule.bot_id, rule.origin, rule.private_origin) == (self.bot_id, self.session_id, self.is_private)):
                continue
            if not matches(rule.value, text):
                continue
            key = (rule.bot_id, rule.origin, rule.private_origin, rule.task_name, rule.value)
            allowed = (private and destination == rule.recipient and rule.recipient != ESCROW) or (
                completed
                and rule.released
                and rule.reveal_at_end
                and destination == rule.origin
                and private == rule.private_origin
            )
            permissions[key] = permissions.get(key, False) or bool(allowed)
        if False in permissions.values():
            return tool_failure(
                "task_content_private",
                "这条消息含有当前接收者不能查看的任务内容，尚未发送。重新组织回复，进行中只说公开进度、轮到谁和可选行动。结算时用 purpose=conclude 内部核对；只需公布结果时，以 completed=true 保存并省略 reveal_recipients，只发送结果。",
                retryable=True,
                delivery_state="not_attempted",
            )
        return None


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (tuple, list)):
        for element in value:
            yield from _strings(element)
    elif isinstance(value, dict):
        for element in value.values():
            yield from _strings(element)


def protect_tool(tool, audience, binding=None, *, platform="unknown"):
    """Guard the executable tool, including direct-text and budget fallback invocations."""
    name = tool.name
    if name == "send_private_message":  # Its factory checks the resolved member ID.
        return tool
    if not (
        name.startswith(("send_", "schedule_"))
        or name
        in {
            "reply_user",
            "request_cross_group_coordination",
            "request_friend",
            "generate_image",
            "create_scheduled_task",
            "update_scheduled_task",
            "create_file",
        }
    ):
        return tool
    original = getattr(tool, "coroutine", None)
    if original is None:
        return tool

    @wraps(original)
    async def checked(*args, **kwargs):
        destination, private = audience.session_id, audience.is_private
        if name in {"send_group_message", "request_cross_group_coordination"}:
            destination, private = kwargs.get("group_id", kwargs.get("target_group_id", "")), False
        elif name == "request_friend":
            destination, private = kwargs.get("target_user_id", ""), True
        material = kwargs.get("content", "") if name == "reply_user" else ""
        round_name = binding.name if binding else ""
        rendered = None
        if round_name and ROUND_REF.search(material):
            from .task_rounds import render_material
            try:
                rendered = await render_material(audience.bot_id, destination, private, round_name, material)
            except ValueError as error:
                return tool_failure("task_content_private", str(error), retryable=True, delivery_state="not_attempted")
            if kwargs.get("meme_intent") or kwargs.get("meme_only"):
                return tool_failure("invalid_material_message", "公开材料请直接发送文字。", retryable=True, delivery_state="not_attempted")
            kwargs = {**kwargs, "content": ""}
        pieces = list(_strings(args))
        pieces.extend(_strings({k: v for k, v in kwargs.items() if k != "runtime"}))
        # Ordered text segments may together spell a protected value.
        parts = kwargs.get("parts", [])
        if name == "send_ordered_message" and isinstance(parts, list):
            pieces.append("".join(str(part.get("text", "")) for part in parts if isinstance(part, dict)))
        blocked = await audience.check("\n".join(pieces), destination, private)
        if blocked:
            return blocked
        if rendered is not None:
            from .task_delivery import reserve, set_delivery_state
            ticket, blocked = await reserve(audience.bot_id, destination, private, round_name, destination,
                "", None, "", False, rendered, kind="board", material_step=" ".join(material.split()), platform=platform)
            if blocked:
                return blocked
            kwargs["content"] = rendered
            reply = await original(*args, **kwargs)
            outcome = parse_tool_result(reply) or {}
            message_id = (outcome.get("data") or {}).get("message_id")
            if outcome.get("ok") and message_id is not None and is_reliable_platform_id(str(message_id)):
                await set_delivery_state(ticket, "sent", str(message_id))
            elif outcome.get("delivery_state") == "not_attempted":
                await set_delivery_state(ticket, "rejected")
            else:
                await set_delivery_state(ticket, "delivery_unknown")
                return tool_failure("send_unconfirmed", "公共材料的发送回执不明，请核实后再推进。", delivery_state="unknown")
            return reply
        return await original(*args, **kwargs)

    return tool.model_copy(update={"coroutine": checked})
