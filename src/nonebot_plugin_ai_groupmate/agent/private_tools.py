from typing import Any

from nonebot import get_bots
from sqlalchemy import Select
from nonebot.log import logger
from langchain.tools import tool
from nonebot.adapters import Bot
from nonebot.exception import ActionFailed
from nonebot_plugin_orm import get_session
from nonebot_plugin_uninfo import SceneType, QryItrface
from nonebot_plugin_alconna import Target, UniMessage

from ..model import ChatHistory
from .delivery import OutboundIdentity, finalize_delivery
from .task_rounds import render_material
from ..reply_guard import is_request_active
from .task_privacy import REFERENCE, TaskAudience, task_items, expand_items
from .tool_results import tool_failure, tool_skipped, tool_success, parse_tool_result
from .contact_tools import receipt_message_id, shared_group_members
from .task_delivery import TaskBinding, reserve, set_delivery_state
from ..runtime_config import get_runtime_config
from .private_routing import private_sender, send_account_text
from ..message_rollout import message_pilot_enabled
from ..task_disclosure import ROUND_REF
from ..message_metadata import is_reliable_platform_id


def create_private_message_tool(
    db_session,
    session_id: str,
    request_id: str | None,
    interface: QryItrface | None,
    *,
    bot_id: str | None,
    bot_name: str,
    bot: Bot | None = None,
    group_members: list[Any] | None = None,
    is_private: bool = False,
    requester: str | None = None,
    binding: TaskBinding | None = None,
    platform: str = "unknown",
    pending: dict[str, dict] | None = None,
    confirmed_sender: Bot | None = None,
    expected_version: int | None = None,
):
    async def _resolve_group_member(
        target_user_id: str | None, target_name: str | None, group_id: str
    ) -> tuple[str | None, str | None, str | None]:
        if interface is None:
            return None, "missing_member_context", "缺少群成员接口，无法确认私聊目标。"

        target_user_id = str(target_user_id or "").strip()
        target_name = str(target_name or "").strip()
        if not target_user_id and not target_name:
            return None, "missing_target", "缺少私聊目标，请提供 target_user_id 或 target_name。"

        try:
            if is_private:
                members = await shared_group_members(interface, group_id, requester or "")
            elif group_members is None:
                members = await interface.get_members(SceneType.GROUP, session_id)
            else:
                members = group_members
        except Exception as e:
            logger.warning(f"获取群成员失败，无法主动私聊: {e}")
            return None, "member_lookup_failed", "获取群成员失败，无法确认私聊目标。"

        name_to_ids: dict[str, set[str]] = {}
        member_ids: set[str] = set()
        for member in members:
            member_id = str(member.id)
            member_ids.add(member_id)
            aliases = {
                getattr(member, "name", None),
                getattr(member, "nick", None),
                getattr(getattr(member, "user", None), "name", None),
                getattr(getattr(member, "user", None), "nick", None),
            }
            for alias in aliases:
                if alias:
                    name_to_ids.setdefault(str(alias).strip(), set()).add(member_id)

        if target_user_id:
            if target_user_id not in member_ids:
                return None, "target_not_found", "目标用户不在当前群内，已拒绝主动私聊。"
            if bot_id is not None and target_user_id == str(bot_id):
                return None, "cannot_message_self", "不能给自己发送私聊。"
            return target_user_id, None, None

        matches = name_to_ids.get(target_name)
        if not matches:
            return None, "target_not_found", f"找不到群成员 {target_name!r}。"
        if len(matches) > 1:
            return None, "ambiguous_target", "有同名群成员，请提供用户 ID。"
        resolved_id = next(iter(matches))
        if bot_id is not None and resolved_id == str(bot_id):
            return None, "cannot_message_self", "不能给自己发送私聊。"
        return resolved_id, None, None

    @tool("send_private_message")
    async def send_private_message(
        content: str,
        target_user_id: str | None = None,
        target_name: str | None = None,
        reason: str | None = None,
        shared_group_id: str | None = None,
        task_name: str = "",
        reply_topic: str = "",
        after_delivery_id: str = "",
        standalone: bool = False,
    ) -> str:
        """
        给当前群或指定共同群的成员发送私聊消息。

        适用于私下询问、个人分工、收集反馈和传递私密信息。代为询问时在正文中说明反馈去向。
        QQ 私聊自动按好友关系和任务回执绑定发送账号。返回 friend_required 后可用 request_friend 邀约并续办。回执不明时勿重发。
        不要群发，不要骚扰，不要绕过用户明确拒绝。

        Args:
            content: 要私聊发送的文本。
            target_user_id: 目标用户 ID，必须是当前群成员。
            target_name: 目标用户昵称/名称；不知道 ID 时使用。
            reason: 简短说明为什么需要私聊。
            shared_group_id: 从私聊向其他成员发送消息时必填的共同群号。
            task_name: 任务联络对应的底稿名，默认沿用本轮读写的任务。续办时先读底稿和投递回执。
            reply_topic: 群里需要对方答复时，填对方能识别的简短主题（例如“球场”），供答复时区分去向。
            after_delivery_id: 确有新的后续事项时引用同一人前一步成功回执。补发原分工时留空。
            standalone: 与已有任务无关的一次性新消息才设 true。
        """
        if request_id is not None and not await is_request_active(session_id, request_id):
            return tool_skipped(
                "request_expired",
                "请求已过期，已取消主动私聊。",
                delivery_state="not_attempted",
            )

        content = str(content or "").strip()
        if not content:
            return tool_failure(
                "empty_content",
                "主动私聊内容为空，未发送。",
                delivery_state="not_attempted",
            )

        group_id = str(shared_group_id or "").strip() if is_private else session_id
        if not group_id:
            return tool_failure("missing_group", "请提供共同群号。")
        target_id, reason_code, error = await _resolve_group_member(
            target_user_id,
            target_name,
            group_id,
        )
        if error or not target_id:
            return tool_failure(
                reason_code or "target_resolution_failed",
                error or "无法确认主动私聊目标。",
                retryable=reason_code in {"missing_target", "target_not_found"},
                delivery_state="not_attempted",
            )

        if is_private and target_id == requester:
            return tool_skipped("current_chat", "请使用 reply_user 回复当前私聊。")
        name = task_name.strip() or (binding.name if binding and not standalone else "")
        original_content = content
        material = bool(ROUND_REF.search(content))
        if material:
            try:
                content = await render_material(str(bot_id), session_id, is_private, name, content, target_id)
            except ValueError as error:
                return tool_failure("invalid_private_reference", str(error), retryable=True, delivery_state="not_attempted")
        elif REFERENCE.search(content):
            async with get_session() as db:
                items = await task_items(db, str(bot_id), session_id, is_private, name)
            try:
                content = expand_items(content, items, target_id)
            except ValueError as error:
                return tool_failure("invalid_private_reference", str(error), retryable=True, delivery_state="not_attempted")
        if bot_id:
            blocked = await TaskAudience(str(bot_id), session_id, is_private).check(reply_topic if material else content, target_id, True)
            if blocked:
                return blocked
        # Preserve the return route in the recipient's conversation.
        origin = f"共同群 {group_id} 的用户 {requester}" if is_private else f"群 {session_id}"
        topic = reply_topic.strip()
        if binding and not name and topic and not is_private:
            return tool_failure(
                "missing_task", "需要代群收集反馈，请先保存对应任务，再按任务联系对方。", retryable=True
            )
        if not topic and ("？" in content or "?" in content):
            topic = (name or content)[:80]
        if len(topic) > 80:
            return tool_failure("invalid_topic", "请提供不超过 80 字的简短主题。")
        content = f"【来自{origin}】\n{content}"
        latest_private_msg = (
            (
                await db_session.execute(
                    Select(ChatHistory)
                    .where(
                        ChatHistory.session_id == target_id,
                        ChatHistory.content_type == "bot",
                    )
                    .order_by(ChatHistory.msg_id.desc())
                    .limit(1)
                )
            )
            .scalars()
            .first()
        )
        if not name and latest_private_msg and latest_private_msg.content.endswith(content):
            return tool_skipped(
                "duplicate_message",
                "检测到重复私聊内容，已跳过发送。",
                delivery_state="not_attempted",
            )

        ticket = None
        try:
            # Do not retain the duplicate-check transaction while waiting for
            # the adapter to send the private message.
            await db_session.commit()
            if request_id is not None and not await is_request_active(session_id, request_id):
                return tool_skipped("request_expired", "请求已结束。", delivery_state="not_attempted")
            sender = None
            sender_id = bot_id
            host = bot or get_bots().get(str(bot_id))
            if platform == "OneBot V11" or (host is not None and host.adapter.get_name() == "OneBot V11"):
                if host is None or str(host.self_id) != str(bot_id):
                    return tool_failure("friend_route_unavailable", "主持账号暂时不可用。", retryable=True, delivery_state="not_attempted")
                try:
                    if confirmed_sender is not None:
                        sender, blocked = confirmed_sender, None
                    else:
                        sender, blocked = await private_sender(host, session_id, is_private, name, target_id)
                except Exception as error:
                    logger.warning(f"读取私聊账号失败 error_type={type(error).__name__}")
                    return tool_failure("friend_route_unavailable", "暂时无法核对私聊账号，请稍后重试。", retryable=True, delivery_state="not_attempted")
                if blocked:
                    info = parse_tool_result(blocked) or {}
                    if pending is not None and info.get("reason_code") == "friend_required":
                        # Keep the original references, not expanded private task material.
                        pending[target_id] = {
                            "sender_id": info["data"]["sender_bot_id"], "group": group_id,
                            "args": {"content": original_content, "target_user_id": target_id,
                                     "shared_group_id": group_id, "task_name": name, "reply_topic": reply_topic,
                                     "after_delivery_id": after_delivery_id, "standalone": standalone},
                        }
                    return blocked
                if sender is None:
                    return tool_failure("friend_route_unavailable", "暂时无法确认私聊发送账号。", retryable=True, delivery_state="not_attempted")
                sender_id = str(sender.self_id)
                if request_id is not None and not await is_request_active(session_id, request_id):
                    return tool_skipped("request_expired", "请求已结束。", delivery_state="not_attempted")
            if bot_id:
                ticket, blocked = await reserve(
                    bot_id,
                    session_id,
                    is_private,
                    name,
                    target_id,
                    topic,
                    request_id,
                    after_delivery_id.strip(),
                    standalone,
                    content,
                    platform=platform,
                    sender_bot_id=sender_id,
                    material_step="hand" if material else "",
                    expected_version=expected_version,
                )
                if blocked:
                    return blocked
            if sender is not None:
                result = await send_account_text(sender, target_id, content, private=True)
            else:
                target = Target(id=target_id, private=True, self_id=bot_id)
                result = await UniMessage.text(content).send(target=target)
            msg_id = receipt_message_id(result.msg_ids)
            if ticket:
                if not is_reliable_platform_id(msg_id):
                    await set_delivery_state(ticket, "delivery_unknown")
                    return tool_failure("send_unconfirmed", "回执不明，请核实后再继续。", delivery_state="unknown")
                await set_delivery_state(ticket, "sent", msg_id)

            def record(message_id):
                return [
                    ChatHistory(
                        session_id=target_id,
                        user_id=bot_name,
                        content_type="bot",
                        user_name=bot_name,
                        content=f"id: {message_id}\n{content}",
                    ),
                    ChatHistory(
                        session_id=session_id,
                        user_id=bot_name,
                        content_type="bot",
                        user_name=bot_name,
                        content=f"id: system\n已主动私聊用户 {target_id}",
                    ),
                ]

            receipt = await finalize_delivery(
                db_session,
                target_id,
                result,
                record=record,
                outbound_identity=OutboundIdentity(platform, "private", sender_id or bot_name, bot_name),
                outbound_message=UniMessage.text(content),
                recovery_enabled=message_pilot_enabled(get_runtime_config(), target_id, is_private=True),
            )
            logger.info(f"已主动私聊用户 {target_id}")
            return tool_success(
                "private_message_sent",
                receipt.note or f"已主动私聊用户 {target_id}。",
                data={
                    "target_user_id": target_id,
                    "sender_bot_id": sender_id,
                    "message_id": msg_id,
                    "history_saved": receipt.history_saved,
                    "delivery_id": ticket.id if ticket else None,
                },
                delivery_state="completed",
            )
        except ActionFailed:
            if ticket:
                await set_delivery_state(ticket, "rejected")
            return tool_failure(
                "private_message_rejected",
                "协议端拒绝了本次私聊。若任务需要建立好友联系，可尝试好友申请，待通过后再继续。",
            )
        except Exception as error:
            logger.warning(f"主动私聊发送失败: target_id={target_id}, error_type={type(error).__name__}")
            await db_session.rollback()
            if ticket:
                await set_delivery_state(ticket, "delivery_unknown")
            return tool_failure(
                "send_failed",
                "主动私聊发送失败；投递结果可能未知，请勿立即重试。",
                delivery_state="unknown",
            )

    return send_private_message
