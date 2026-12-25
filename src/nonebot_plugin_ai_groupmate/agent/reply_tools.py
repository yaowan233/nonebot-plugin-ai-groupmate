import re
from typing import Any, Literal
from collections.abc import Callable, Awaitable

from nonebot.log import logger
from langchain.tools import tool
from nonebot_plugin_uninfo import SceneType, QryItrface
from nonebot_plugin_alconna import Target, UniMessage

from ..model import ChatHistory
from .rounds import record_reply
from .delivery import OutboundIdentity, send_and_finalize
from .feedback import post_context
from .chat_text import plain_chat_text, wants_original_format
from .hobby_media import send_part, prepare_display
from ..reply_guard import is_request_active
from .member_tools import member_aliases
from .tool_results import tool_failure, tool_skipped, tool_success, parse_tool_result
from .outbound_plan import compose_segments
from .schedule_tools import _create_task, resolve_promise
from ..message_metadata import is_reliable_platform_id
from ..message_repository import find_by_platform_id, structured_id_in_scope
from ..cross_group_privacy import hide_other_group_ids


async def resolve_reply_target(db_session, session_id: str, reply_to: str | None, *, current_message_id: str | None = None, replied_message_id: str | None = None, outbound_identity: OutboundIdentity | None = None) -> str | None:
    """Resolve a quote to a transport ID belonging to the bound conversation."""
    if reply_to is None:
        return None
    requested = reply_to.strip()
    target = current_message_id if requested == "current" else requested
    if not is_reliable_platform_id(target):
        raise ValueError("没有可引用的目标消息，请使用当前消息或当前会话中的有效消息ID。")
    target = str(target).strip()
    if target in {current_message_id, replied_message_id}:
        return target
    if outbound_identity is not None:
        found = await structured_id_in_scope(db_session, session_id=session_id, message_id=target,
                                             platform=outbound_identity.platform, scope=outbound_identity.scope)
        if found is True:
            return target
        if found is False:
            raise ValueError("当前会话中找不到该消息，未执行引用回复。请核对平台消息ID，不要使用数据库记录ID。")
    if await find_by_platform_id(db_session, session_id, target):
        return target
    raise ValueError("当前会话中找不到该消息，未执行引用回复。请核对平台消息ID，不要使用数据库记录ID。")


def compose_image_reply(image: UniMessage, text: str = "", quoted_id: str | None = None) -> UniMessage:
    """Build one native message chain for an image, optional text, and a quote."""
    return compose_segments(([UniMessage.text(text)] if text else []) + [image], quoted_id)


def image_reply_rows(*, session_id: str, bot_name: str, message_id: str, image_content: str, text: str = "", quoted_id: str | None = None, media_id: int | None = None) -> list[ChatHistory]:
    header = f"id: {message_id}\n" + (f"回复id: {quoted_id}\n" if quoted_id is not None else "")
    rows = []
    if text:
        rows.append(ChatHistory(session_id=session_id, user_id=bot_name, user_name=bot_name, content_type="bot", content=header + text))
    rows.append(ChatHistory(session_id=session_id, user_id=bot_name, user_name=bot_name, content_type="bot", content=header + image_content, media_id=media_id))
    return rows


def record_image_reply(db_session, **kwargs) -> None:
    """Compatibility writer for callers that manage their own transaction."""
    for row in image_reply_rows(**kwargs):
        db_session.add(row)


def create_reply_tool(
    db_session,
    session_id: str,
    request_id: str | None = None,
    interface: QryItrface | None = None,
    *,
    send_target: Target | None = None,
    bot_name: str,
    parse_msg_meta: Callable[[str], tuple[str | None, str | None, str]],
    group_members: list[Any] | None = None,
    current_user_id: str | None = None,
    repeat_text: str | None = None,
    request_text: str = "",
    current_message_id: str | None = None,
    replied_message_id: str | None = None,
    recovery_enabled: bool = True,
    outbound_identity: OutboundIdentity | None = None,
    cross_group_spaces: dict[str, list[str]] | None = None,
    casual_meme_sender: Callable[..., Awaitable[str | None]] | None = None,
    promise_bot_id: str | None = None,
    on_confirmed_text: Callable[[str], None] | None = None,
):
    """
    核心工具：用于发送消息。
    """
    attempted_sends: set[tuple[str, str | None]] = set()

    def _normalize_text(text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _dedupe_consecutive_lines(text: str) -> str:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return text
        deduped: list[str] = []
        for line in lines:
            if deduped and deduped[-1] == line:
                continue
            deduped.append(line)
        return "\n".join(deduped)

    @tool("reply_user")
    async def reply_user(
        content: str,
        next_step: Literal["end", "continue"] = "end",
        reply_to: str | None = None,
        meme_intent: str = "",
        meme_only: bool = False,
        promise_text: str = "",
        promise_minutes: int = 0,
    ) -> str:
        """向当前聊天发一条消息。配图文字可以随发图工具的 text 一起发。
        Args:
            content: 正文。@ 当前发言者用 @current，@ 他人用 @用户ID 加空白或标点；未知 ID 可查 list_members。
            next_step: 默认 end，发送后结束本轮。还有新内容要发时用 continue。
            reply_to: 引用当前消息填 current，引用其他消息填本会话真实平台 ID；默认不引用。
            meme_intent: 闲聊配表情包时写情绪和回应对象。
            meme_only: 只发表情包；content 作未匹配到图时的兜底。
            promise_text: 自主看群时，确实要承诺稍后在本群发固定文字，填将来要发的原文。普通委托用定时工具。
            promise_minutes: 和 promise_text 同填，10 到 10080 分钟。"""
        if request_id is not None and not await is_request_active(
            session_id, request_id
        ):
            return tool_skipped(
                "request_expired",
                "这轮请求已结束或取消，没有继续发送。",
                delivery_state="not_attempted",
            )

        if not content or not content.strip():
            return tool_failure(
                "empty_content",
                "内容为空，未发送。",
                delivery_state="not_attempted",
            )

        if repeat_text is not None:
            expected = _normalize_text(repeat_text)
            actual = _normalize_text(content)
            if actual != expected or next_step != "end":
                return tool_failure(
                    "repeat_constraint_violation",
                    "当前是复读队形：只能原样复读并结束，或者调用 finish 保持沉默。",
                    delivery_state="not_attempted",
                )
            # 使用识别到的原文，避免模型添加不可见空白或改变换行。
            content = repeat_text

        # The reviewer chose a real message from this group. Never let the
        # writing turn infer a different target from chat text or user input.
        source = post_context.get()
        if source and source.revision:
            if reply_to and reply_to != source.anchor:
                return tool_failure("invalid_reply_target", "开场只能引用先前选定的本群消息。", delivery_state="not_attempted")
            reply_to = source.anchor

        display = None
        send_started = False
        try:
            try:
                quoted_id = await resolve_reply_target(db_session, session_id, reply_to, current_message_id=current_message_id, replied_message_id=replied_message_id, outbound_identity=outbound_identity)
            except ValueError as error:
                return tool_failure("invalid_reply_target", str(error), delivery_state="not_attempted")
            if repeat_text is None:
                content = plain_chat_text(content.strip(), request_text=request_text)
                if not wants_original_format(request_text) and "```" not in content and "~~~" not in content:
                    content = _dedupe_consecutive_lines(content)
            content = hide_other_group_ids(content, session_id, cross_group_spaces or {})
            if (source and source.display and source.caption_limit
                    and (len(content) > source.caption_limit or len(content.splitlines()) > 1)):
                return tool_failure("shorter_caption", f"成品会一起发。只留一句自己的感受，最多{source.caption_limit}字，不展开过程。",
                                    retryable=True, delivery_state="not_attempted")
            current_pattern = r"(?<![\w@])@current(?=$|[\s，。,.!！?？:：;；、)）\]\"'”’])"
            if re.search(current_pattern, content, re.IGNORECASE):
                if not current_user_id:
                    return tool_failure("invalid_mention_target", "没有可确认的本轮发言者，未发送。", delivery_state="not_attempted")
                content = re.sub(current_pattern, lambda _: "@" + str(current_user_id), content, flags=re.IGNORECASE)
            normalized_content = _normalize_text(content)
            if (normalized_content, quoted_id) in attempted_sends:
                return tool_skipped("duplicate_reply", "本轮已尝试发送该消息，请勿重复发送。", delivery_state="not_attempted")

            promising = bool(promise_text or promise_minutes)
            if promising and (not promise_bot_id or not promise_text.strip() or len(promise_text) > 400
                              or not 10 <= promise_minutes <= 10080 or next_step != "end" or meme_only):
                return tool_failure("invalid_promise", "没有安排后续消息。请说明限制或不作承诺。", delivery_state="not_attempted")
            claimed = False
            if source and source.display:
                from ..participation import delivery_context

                target = delivery_context.get()
                if (not source.claim or not target or not target[1] or target[0][1] != session_id
                        or promising or meme_only or next_step != "end"):
                    return tool_skipped("invalid_display", "本轮不能展示作品。", delivery_state="not_attempted")
                await db_session.commit()
                display = await prepare_display(target[0], source.title, source.revision)
                if not display:
                    return tool_skipped("unavailable_display", "作品未通过展示检查，先留着。", delivery_state="not_attempted")
                meme_intent = ""
            if not promising and casual_meme_sender is not None and meme_intent.strip() and next_step == "end" and repeat_text is None and "@" not in content:
                if source and source.claim:
                    if not await source.claim():
                        return tool_skipped("expired_opening", "开场机会已过。", delivery_state="not_attempted")
                    claimed = True
                try:
                    result = await casual_meme_sender(intent=meme_intent.strip()[:500], text=content, image_only=meme_only, reply_to=reply_to)
                except Exception as error:
                    logger.warning(f"[CasualMeme] outcome=unavailable error_type={type(error).__name__}")
                    await db_session.rollback()
                    result = None
                if result is not None:
                    return result

            # Sending can block; release the pooled connection first.
            await db_session.commit()

            name_to_id: dict[str, str] = {}
            members = group_members
            if members is None and interface is not None:
                try:
                    members = await interface.get_members(SceneType.GROUP, session_id)
                except Exception as e:
                    logger.warning(f"获取群成员失败，降级为纯文本发送: {e}")
                    members = None
            if members is not None:
                aliases_to_ids: dict[str, set[str]] = {}
                for member in members:
                    target_id = str(member.id)
                    for alias in member_aliases(member):
                        aliases_to_ids.setdefault(alias, set()).add(target_id)
                name_to_id.update({alias: next(iter(ids)) for alias, ids in aliases_to_ids.items() if len(ids) == 1})
                name_to_id.update({str(member.id): str(member.id) for member in members})
            if current_user_id:
                name_to_id[str(current_user_id)] = str(current_user_id)

            punctuation = "，。,.!！?？:：;；、)）]\"'”’"
            at_pattern = re.compile(rf"@(\d+(?=$|[\s{re.escape(punctuation)}])|[^\s@]+)")
            message: UniMessage | None = None

            def append_text(text: str):
                nonlocal message
                if not text:
                    return
                if message is None:
                    message = UniMessage.text(text)
                else:
                    message = message.text(text)

            def append_at(target_id: str):
                nonlocal message
                if message is None:
                    message = UniMessage.at(target_id)
                else:
                    message = message.at(target_id)

            cursor = 0
            for match in at_pattern.finditer(content):
                start, end = match.span()
                raw_name = match.group(1)
                mention_name = raw_name
                suffix = ""
                while mention_name and mention_name[-1] in punctuation:
                    suffix = mention_name[-1] + suffix
                    mention_name = mention_name[:-1]

                target_id = name_to_id.get(mention_name)
                if not target_id:
                    if mention_name.isdigit():
                        return tool_failure("invalid_mention_target", "当前群成员名单中无法确认该用户ID，未发送；请先用query_platform的list_members核对。", delivery_state="not_attempted")
                    continue

                append_text(content[cursor:start])
                append_at(target_id)
                append_text(suffix)
                cursor = end

            append_text(content[cursor:])

            if request_id is not None and not await is_request_active(
                session_id, request_id
            ):
                return tool_skipped(
                    "request_expired",
                    "这轮请求已结束或取消，没有继续发送。",
                    delivery_state="not_attempted",
                )

            if source and source.claim and not claimed and not await source.claim():
                return tool_skipped("expired_opening", "开场机会已过。", delivery_state="not_attempted")
            outgoing = message or UniMessage.text(content)
            if display and display.kind == "image":
                outgoing += UniMessage.image(raw=display.data, mimetype=display.mime, name=display.name)
            outgoing = compose_segments([outgoing], quoted_id)
            def record(msg_id: str) -> list[ChatHistory]:
                return [ChatHistory(
                    session_id=session_id, user_id=bot_name, content_type="bot",
                    content=f"id: {msg_id}\n" + (f"回复id: {quoted_id}\n" if quoted_id is not None else "") + content,
                    user_name=bot_name,
                )]
            promise_data = {}
            if promising:
                from ..participation import group_delivery_allowed

                if not group_delivery_allowed(session_id):
                    return tool_skipped("paused", "主动发言已暂停。", delivery_state="not_attempted")
                scheduled = await _create_task(
                    session_id, request_id, is_private=False, bot_id=promise_bot_id, bot_name=bot_name,
                    task_type="promise", content=hide_other_group_ids(promise_text, session_id, cross_group_spaces or {}),
                    delay_minutes=promise_minutes, delay_hours=0,
                )
                task_result = parse_tool_result(scheduled)
                if not task_result or not task_result["ok"]:
                    return scheduled
                promise_data = {"promise_job_id": task_result["data"]["job_id"]}
            attempted_sends.add((normalized_content, quoted_id))
            send_started = True
            options: dict[str, Any] = {"target": send_target} if send_target is not None else {}
            if display:
                options["fallback"] = False
            confirmed, resolved = False, False
            try:
                delivery = await send_and_finalize(db_session, session_id, outgoing, send_options=options, record=record,
                                                   recovery_enabled=recovery_enabled, outbound_identity=outbound_identity,
                                                   reply_to_id=quoted_id)
                confirmed = is_reliable_platform_id(delivery.message_id)
            finally:
                if promise_data:
                    resolved = await resolve_promise(promise_data["promise_job_id"], confirmed)
            if promise_data and (not confirmed or not resolved):
                return tool_failure("promise_unconfirmed", "未确认承诺的发送和登记，不要重复发送，请核实任务状态。",
                                    delivery_state="unknown")
            if delivery.history_saved and is_reliable_platform_id(delivery.message_id):
                from .feedback import confirmed_text

                if on_confirmed_text:
                    on_confirmed_text(delivery.message_id)
                    record_reply(session_id, delivery.message_id, content)
                artifact_id = ""
                if display and display.kind == "image":
                    artifact_id = delivery.message_id
                elif display and (request_id is None or await is_request_active(session_id, request_id)):
                    try:
                        artifact_id = await send_part(db_session, session_id, bot_name, display, options=options,
                                                      recovery=recovery_enabled, identity=outbound_identity)
                    except Exception as error:
                        logger.warning(f"[作品展示] 未确认附件 type={type(error).__name__}")
                await confirmed_text(session_id, delivery.message_id, content, display=display, artifact_id=artifact_id)
            logger.info(f"Bot已回复: {content}")
            return tool_success(
                "message_sent",
                delivery.note or "消息已发送。",
                data={"message_id": delivery.message_id, "reply_to_message_id": quoted_id, "history_saved": delivery.history_saved,
                      **promise_data},
                delivery_state="completed",
            )
        except Exception as error:
            logger.warning(f"发送消息异常: error_type={type(error).__name__}")
            try:
                await db_session.rollback()
            except Exception as rollback_error:
                logger.warning(f"发送事务回滚失败 error_type={type(rollback_error).__name__}")
            return tool_failure(
                "send_failed",
                "消息发送失败；投递结果可能未知，请勿立即重试。" if send_started else "消息尚未发送。",
                delivery_state="unknown" if send_started else "not_attempted",
            )

    return reply_user
