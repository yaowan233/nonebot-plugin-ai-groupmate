from langchain.tools import tool
from nonebot.adapters import Bot
from nonebot.exception import ActionFailed, ApiNotAvailable
from nonebot_plugin_uninfo import SceneType, QryItrface
from nonebot_plugin_alconna import Target, UniMessage
from nonebot_plugin_uninfo.params import get_interface

from ..model import ChatHistory
from ..reply_guard import is_request_active
from .tool_results import tool_failure, tool_skipped, tool_success
from .task_delivery import TaskBinding, reserve, claim_reply, finish_reply, set_delivery_state, release_rejected_reply
from .private_routing import send_account_text, connected_accounts
from ..message_metadata import is_reliable_platform_id


async def shared_group_members(interface: QryItrface, group_id: str, requester: str):
    """Resolve destinations using the requesting human's membership on this bot."""
    members = await interface.get_members(SceneType.GROUP, group_id)
    return members if any(str(member.id) == requester for member in members) else []


def receipt_message_id(ids: list) -> str:
    if not ids:
        return "unknown"
    raw = ids[-1]
    if isinstance(raw, dict):
        raw = raw.get("message_id", raw.get("msg_id"))
    return str(raw) if isinstance(raw, (str, int)) else "unknown"


def create_contact_tools(
    db_session,
    session_id: str,
    request_id: str | None,
    requester: str,
    interface: QryItrface,
    bot: Bot,
    bot_name: str,
    *,
    is_private: bool,
    group_delivery: bool,
    friend_requests: bool,
    inbound_text: str = "",
    quoted_id: str | None = None,
    inbound_id: str = "",
    platform: str = "unknown",
    binding: TaskBinding | None = None,
    pending: dict[str, dict] | None = None,
    native_friend: bool = False,
):
    named_destinations: set[str] = set()

    async def expired():
        if request_id is not None and not await is_request_active(session_id, request_id):
            return tool_skipped("request_expired", "原请求已结束。", delivery_state="not_attempted")
        return None

    @tool
    async def find_shared_group(group_name: str) -> str:
        """按完整群名查询发起人与 Bot 的共同群。重名时让用户选择群号。"""
        if result := await expired():
            return result
        name = group_name.strip()
        if not name:
            return tool_failure("missing_name", "请提供完整群名。")
        matches = []
        try:
            for scene in await interface.get_scenes(SceneType.GROUP):
                if scene.name == name and await shared_group_members(interface, scene.id, requester):
                    matches.append({"group_id": scene.id, "name": scene.name})
            if len(matches) == 1 and name in inbound_text:
                named_destinations.add(str(matches[0]["group_id"]))
        except Exception:
            return tool_failure("lookup_failed", "当前无法查询共同群。")
        return tool_success("groups_found", "已查询共同群。", data={"groups": matches})

    @tool
    async def send_group_message(
        group_id: str, content: str, after_delivery_id: str = "", standalone: bool = False
    ) -> str:
        """将任务需要公开的文本发送到指定共同群。私聊回传时按用户原话和引用确定事项。独立新消息可指定 standalone，同一任务下一步可引用前一步回执 after_delivery_id。"""
        group_id, content = group_id.strip(), content.strip()
        if not group_id or not content:
            return tool_failure("missing_arguments", "请提供目标群号和消息正文。")
        if not is_private and group_id == session_id:
            return tool_skipped("current_group", "当前群消息请用 reply_user。")
        if result := await expired():
            return result
        origin = f"用户 {requester} 的私聊" if is_private else f"群 {session_id}"
        outgoing = f"【来自{origin}】\n{content}"
        ticket = None
        attempt = None
        group_bot = bot

        async def verify_route(owner_id):
            nonlocal group_bot
            group_interface = interface
            try:
                if owner_id != str(bot.self_id):
                    group_bot = connected_accounts(bot).get(owner_id)
                    group_interface = get_interface(group_bot) if group_bot else None
                members = await shared_group_members(group_interface, group_id, requester) if group_interface else []
            except Exception:
                members = []
            if not members:
                return tool_failure("group_unavailable", "主持账号离线或无法确认该群是共同群。", retryable=True, delivery_state="not_attempted")
            return await expired()

        if is_private:
            ticket, blocked = await claim_reply(
                bot.self_id,
                requester,
                group_id,
                inbound_text,
                quoted_id,
                inbound_id,
                content,
                explicit_destination=group_id in named_destinations,
                verify_route=verify_route,
                platform=platform,
            )
            if blocked:
                return blocked
        if not ticket:
            if blocked := await verify_route(str(bot.self_id)):
                return blocked
            attempt, blocked = await reserve(
                str(bot.self_id),
                session_id,
                is_private,
                binding.name if binding and not standalone else "",
                group_id,
                "",
                inbound_id or request_id,
                after_delivery_id.strip(),
                standalone,
                outgoing,
                platform=platform,
                kind="group",
            )
            if blocked:
                return blocked
        delivery_attempt = ticket[1] if ticket else attempt
        if delivery_attempt is None:
            return tool_failure("missing_delivery_claim", "尚未取得投递记录，请稍后重试。", retryable=True, delivery_state="not_attempted")
        try:
            if group_bot is not bot:
                receipt = await send_account_text(group_bot, group_id, outgoing, private=False)
            else:
                receipt = await UniMessage.text(outgoing).send(
                    target=Target(id=group_id, private=False, self_id=bot.self_id), bot=bot
                )
        except (ActionFailed, ApiNotAvailable):
            if attempt:
                await set_delivery_state(attempt, "rejected")
            if ticket:
                await release_rejected_reply(ticket)
            return tool_failure("group_message_rejected", "协议端拒绝发送，待答事项已保留。")
        except Exception:
            await set_delivery_state(delivery_attempt, "delivery_unknown")
            return tool_failure("send_unconfirmed", "未取得群消息投递回执，请勿重复发送。", delivery_state="unknown")
        message_id = receipt_message_id(receipt.msg_ids)
        if not is_reliable_platform_id(message_id):
            await set_delivery_state(delivery_attempt, "delivery_unknown")
            return tool_failure("send_unconfirmed", "未取得群消息回执，请勿重复发送。", delivery_state="unknown")
        if ticket:
            await finish_reply(ticket, message_id)
        else:
            await set_delivery_state(delivery_attempt, "sent", message_id)
        db_session.add(
            ChatHistory(
                session_id=group_id,
                user_id=bot_name,
                user_name=bot_name,
                content_type="bot",
                content=f"id: {message_id}\n{outgoing}",
            )
        )
        db_session.add(
            ChatHistory(
                session_id=session_id,
                user_id=bot_name,
                user_name=bot_name,
                content_type="bot",
                content=f"id: system\n已向群 {group_id} 发送消息。",
            )
        )
        return tool_success(
            "group_message_sent",
            "群消息已发送。",
            data={
                "group_id": group_id,
                "message_id": message_id,
                "delivery_id": delivery_attempt.id,
            },
            delivery_state="completed",
        )

    @tool
    async def request_friend(target_user_id: str, comment: str, shared_group_id: str = "", invitation_text: str = "") -> str:
        """有明确联络意愿时邀请共同群成员加好友，确认后只续办同轮对该人的未发私聊。
        comment 只用于原生验证。无原生接口时在当前群公开发送 invitation_text，请用自己的口吻简短邀请，勿带私密内容和账号。
        私聊中须提供共同群号，不会自动在其他群公开邀请。"""
        from .friendship import invite
        group_id = shared_group_id.strip() if is_private else session_id
        target = target_user_id.strip()
        if (
            not group_id.isascii()
            or not group_id.isdecimal()
            or not target.isascii()
            or not target.isdecimal()
            or target == bot.self_id
        ):
            return tool_failure("invalid_target", "需要有效的共同群号和成员 QQ 号。")
        try:
            members = await shared_group_members(interface, group_id, requester)
        except Exception:
            members = []
        if not any(str(member.id) == target for member in members):
            return tool_failure("member_unavailable", "无法确认共同群中的好友目标。", delivery_state="not_attempted")
        if result := await expired():
            return result
        return await invite(bot, group_id, session_id, is_private, requester, target, bot_name,
                            native_friend, comment, invitation_text, (pending or {}).get(target), request_id)

    @tool
    async def cancel_friend_invitation(target_user_id: str) -> str:
        """本人拒绝邀约或发起人撤回等待时使用。填原收件人 ID。不会删除已建立的好友关系。"""
        from .friendship import cancel_invitations

        if result := await expired():
            return result
        if await cancel_invitations(str(bot.self_id), session_id, requester, recipient=target_user_id.strip()):
            return tool_success("invitation_cancelled", "已停止等待并清除待发私聊。")
        return tool_skipped("invitation_not_found", "当前会话没有可撤销的邀约。")

    available = [find_shared_group, send_group_message] if group_delivery else []
    if friend_requests and bot.adapter.get_name() == "OneBot V11":
        available.extend([request_friend, cancel_friend_invitation])
    return available
