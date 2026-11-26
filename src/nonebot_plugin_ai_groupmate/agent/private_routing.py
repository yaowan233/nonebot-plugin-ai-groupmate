"""Choose and pin the OneBot account used for an agent contact."""

from types import SimpleNamespace

from nonebot import get_bots
from sqlalchemy import select
from nonebot.adapters import Bot
from nonebot_plugin_orm import get_session

from ..model import BrainAction, TaskDelivery
from .tool_results import tool_failure


def connected_accounts(host: Bot) -> dict[str, Bot]:
    return {str(b.self_id): b for b in get_bots().values() if b.adapter is host.adapter}


async def private_sender(host: Bot, origin: str, private: bool, name: str, recipient: str):
    accounts = connected_accounts(host)
    host_id = str(host.self_id)
    if recipient in accounts:
        return None, tool_failure(
            "cannot_message_self", "不能把在线 Bot 当作任务成员。", delivery_state="not_attempted"
        )
    query = select(TaskDelivery.sender_bot_id).where(
        TaskDelivery.recipient == recipient, TaskDelivery.destination_kind == "private"
    )
    async with get_session() as db:
        pinned = None
        if name:
            pinned = await db.scalar(
                query.where(
                    TaskDelivery.bot_id == host_id,
                    TaskDelivery.origin == origin,
                    TaskDelivery.private_origin == private,
                    TaskDelivery.task_name == name,
                )
                .order_by(TaskDelivery.created_at, TaskDelivery.id)
                .limit(1)
            )
        if pinned:
            candidates = [pinned]
        else:
            last = await db.scalar(
                query.join(BrainAction, BrainAction.action_id == TaskDelivery.id)
                .where(
                    TaskDelivery.sender_bot_id.in_(accounts),
                    BrainAction.status == "confirmed",
                    BrainAction.platform == host.adapter.get_name(),
                )
                .order_by(BrainAction.updated_at.desc(), TaskDelivery.id.desc())
                .limit(1)
            )
            candidates = dict.fromkeys([last, host_id, *sorted(accounts)])
    unknown = False
    for account in candidates:
        if account is None:
            continue
        bot = accounts.get(account)
        if bot is None:
            unknown = True
            continue
        try:
            friends = await bot.call_api("get_friend_list")
            if not isinstance(friends, list) or not all(
                isinstance(f, dict) and f.get("user_id") is not None for f in friends
            ):
                unknown = True
                continue
            if any(str(f["user_id"]) == recipient for f in friends):
                return bot, None
        except Exception:
            unknown = True
    if unknown:
        return None, tool_failure(
            "friend_route_unavailable",
            "私聊账号离线或好友关系暂时无法确认，请稍后重试。",
            delivery_state="not_attempted",
            retryable=True,
        )
    account = pinned or host_id
    return None, tool_failure(
        "friend_required",
        f"请先让该成员添加 Bot QQ {account} 为好友，再继续私聊。",
        data={"sender_bot_id": account},
        delivery_state="not_attempted",
    )


async def send_account_text(bot: Bot, destination: str, content: str, *, private: bool):
    # A group load balancer can replace a subclass's call_api even when Target.self_id is set.
    # Use NoneBot's ordinary API hooks and dispatch to this exact adapter connection.
    kind = "private" if private else "group"
    key = "user_id" if private else "group_id"
    result = await Bot.call_api(
        bot,
        f"send_{kind}_msg",
        **{
            key: int(destination),
            "message": [{"type": "text", "data": {"text": content}}],
        },
    )
    return SimpleNamespace(bot=bot, msg_ids=[result])
