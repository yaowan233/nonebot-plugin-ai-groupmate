import re
import json
import random
import asyncio
import datetime
import traceback
import collections
from typing import Any, Literal

import jieba
from sqlalchemy import Select, func, extract
from nonebot.log import logger
from langchain.tools import tool
from nonebot_plugin_orm import get_session
from nonebot_plugin_alconna import Target, UniMessage

from ..model import ChatHistory, UserRelation
from .delivery import PublishedImage, OutboundIdentity, send_and_finalize
from ..reply_guard import is_request_active
from .tool_results import tool_failure, tool_skipped, tool_success
from .file_workspace import FileWorkspace


def _frequent_words(messages: list[str], stop_words: list[str]) -> list[dict[str, Any]]:
    counts = collections.Counter()
    ignored = set(stop_words)
    for message in messages:
        counts.update(
            word for word in jieba.cut(message)
            if word not in ignored and re.fullmatch(r"[\u4e00-\u9fa5]{2,}", word)
        )
    return [{"word": word, "count": count} for word, count in counts.most_common(8)]


def create_chat_stats_tool(
    db_session,
    session_id: str,
    request_id: str | None,
    user_id: str,
    *,
    stop_words: list[str],
):
    @tool
    async def get_chat_stats(
        section: Literal["activity", "topics", "rankings", "overview"] = "overview",
    ) -> str:
        """查本群今年的聊天统计。activity 查自己的发言量和活跃时段，topics 查自己的常用词和发言样本，rankings 查本群排行，overview 合并个人统计。"""
        if not user_id:
            return tool_failure("missing_user", "缺少当前用户信息。")
        if request_id is not None and not await is_request_active(session_id, request_id):
            return tool_skipped("request_expired", "这轮请求已结束。")

        year = datetime.datetime.now().year
        group_filters = (
            ChatHistory.session_id == session_id,
            ChatHistory.created_at >= datetime.datetime(year, 1, 1),
            ChatHistory.created_at < datetime.datetime(year + 1, 1, 1),
        )
        data: dict[str, Any] = {"year": year}
        try:
            if section == "rankings":
                rankings = {}
                for name, conditions in (
                    ("messages", ()),
                    ("images", (ChatHistory.content_type == "image",)),
                    ("before_5am", (extract("hour", ChatHistory.created_at) < 5,)),
                ):
                    count = func.count(ChatHistory.msg_id)
                    stmt = (
                        Select(ChatHistory.user_id, count)
                        .where(*group_filters, *conditions)
                        .group_by(ChatHistory.user_id)
                        .order_by(count.desc(), ChatHistory.user_id)
                        .limit(3)
                    )
                    entries = []
                    for uid, total in (await db_session.execute(stmt)).all():
                        latest_name = (
                            Select(ChatHistory.user_name)
                            .where(*group_filters, ChatHistory.user_id == uid)
                            .order_by(ChatHistory.created_at.desc(), ChatHistory.msg_id.desc())
                            .limit(1)
                        )
                        name_in_group = (await db_session.execute(latest_name)).scalar()
                        entries.append({"name": name_in_group or str(uid), "count": total})
                    rankings[name] = entries
                data["rankings"] = rankings
            else:
                personal = (*group_filters, ChatHistory.user_id == user_id)
                if section in {"activity", "overview"}:
                    hour = extract("hour", ChatHistory.created_at)
                    hourly = (await db_session.execute(
                        Select(hour, func.count(ChatHistory.msg_id)).where(*personal).group_by(hour).order_by(hour)
                    )).all()
                    data["message_count"] = sum(total for _, total in hourly)
                    data["most_active_hour"] = int(max(hourly, key=lambda row: row[1])[0]) if hourly else None
                if section in {"topics", "overview"}:
                    texts = (await db_session.execute(
                        Select(ChatHistory.content).where(*personal, ChatHistory.content_type == "text")
                    )).scalars()
                    messages = [text for text in texts if text]
                    data["frequent_words"] = await asyncio.to_thread(
                        _frequent_words, messages, stop_words
                    )
                    data["message_samples"] = [
                        text[:160] for text in random.sample(messages, min(8, len(messages)))
                    ]
            return tool_success("chat_stats", "已查询本群记录。", data=data)
        except Exception as error:
            logger.exception(f"查询本群聊天统计失败: {type(error).__name__}")
            return tool_failure("chat_stats_failed", "查询群聊统计失败。", retryable=True)

    return get_chat_stats


def create_relation_tool(
    db_session,
    session_id: str,
    request_id: str | None,
    user_id: str,
    user_name: str | None,
    *,
    bot_name: str,
    up_pic: bytes,
    down_pic: bytes,
    outbound_identity: OutboundIdentity | None = None,
    workspace: FileWorkspace | None = None,
    send_target: Target | None = None,
):
    """
    创建绑定了特定用户的关系管理工具 (支持增删 Tag)
    """

    @tool("update_user_impression")
    async def update_user_impression(
        score_change: int,
        reason: str,
        add_tags: list[str] | str | None = None,
        remove_tags: list[str] | str | None = None,
    ) -> str:
        """
        更新对当前对话用户的好感度和印象标签。
        当用户的言行让你产生情绪波动，或者你发现旧的印象不再准确时调用。
        """
        if not user_id:
            return tool_failure(
                "missing_user",
                "当前没有可更新画像的用户信息。",
                delivery_state="not_attempted",
            )

        if request_id is not None and not await is_request_active(
            session_id, request_id
        ):
            return tool_skipped(
                "request_expired",
                "这轮请求已结束或取消，没有继续更新。",
                delivery_state="not_attempted",
            )

        def normalize_tags(value: list[str] | str | None) -> list[str]:
            if value is None:
                return []
            if isinstance(value, str):
                value = value.strip()
                if not value:
                    return []
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    return [tag.strip() for tag in value.split(",") if tag.strip()]
                if isinstance(parsed, list):
                    return [str(tag).strip() for tag in parsed if str(tag).strip()]
                if isinstance(parsed, str) and parsed.strip():
                    return [parsed.strip()]
                return []
            return [str(tag).strip() for tag in value if str(tag).strip()]

        add_tags = normalize_tags(add_tags)
        remove_tags = normalize_tags(remove_tags)

        async with get_session() as session:
            try:
                stmt = Select(UserRelation).where(UserRelation.user_id == user_id)
                result = await session.execute(stmt)
                relation = result.scalar_one_or_none()

                if not relation:
                    relation = UserRelation(
                        user_id=user_id,
                        user_name=user_name or "",
                        favorability=0,
                        tags=[],
                    )
                    session.add(relation)
                else:
                    await session.refresh(relation, attribute_names=["tags"])

                old_score = relation.favorability
                final_change = score_change

                if old_score < -60 and score_change > 0:
                    final_change = int(score_change * 1.5) + 5
                    logger.info(
                        f"触发救赎机制：原始分 {score_change} -> 修正分 {final_change}"
                    )
                elif old_score > 80 and score_change < 0:
                    final_change = int(score_change * 1.2) - 2
                    logger.info(
                        f"触发破防机制：原始分 {score_change} -> 修正分 {final_change}"
                    )

                relation.favorability += final_change
                relation.favorability = max(-100, min(100, relation.favorability))

                current_tags = list(relation.tags) if relation.tags else []
                if remove_tags:
                    current_tags = [
                        tag for tag in current_tags if tag not in remove_tags
                    ]
                if add_tags:
                    for tag in add_tags:
                        if tag not in current_tags:
                            current_tags.append(tag)
                if len(current_tags) > 8:
                    current_tags = current_tags[-8:]

                relation.tags = current_tags
                relation.user_name = user_name or ""
                favorability = relation.favorability

                if request_id is not None and not await is_request_active(
                    session_id, request_id
                ):
                    await session.rollback()
                    return tool_skipped(
                        "request_expired",
                        "这轮请求已结束或取消，没有继续更新。",
                        delivery_state="not_attempted",
                    )

                await session.commit()

                boundaries = (-70, -40, -15, 5, 25, 50, 70, 90)
                tier_names = (
                    "明显疏远",
                    "保持距离",
                    "稍显克制",
                    "陌生/普通",
                    "有点熟",
                    "朋友/熟人",
                    "好朋友",
                    "非常亲近",
                    "最亲近的人",
                )

                def tier(score: int) -> int:
                    for i, boundary in enumerate(boundaries):
                        if score < boundary:
                            return i
                    return len(boundaries)

                old_tier = tier(old_score)
                new_tier = tier(favorability)
                if old_tier != new_tier:
                    try:
                        if new_tier > old_tier:
                            tip = f"好感度提升！现在的关系是：{tier_names[new_tier]}"
                            image_data = up_pic
                        else:
                            tip = f"好感度下降…现在的关系是：{tier_names[new_tier]}"
                            image_data = down_pic
                        message = UniMessage.image(raw=image_data).text(tip)
                        artifact = None
                        if outbound_identity is not None and workspace is not None:
                            try:
                                artifact = await asyncio.to_thread(workspace.save, image_data, "关系变化.jpg")
                            except Exception as error:
                                logger.warning(f"保存关系图片失败，继续发送 error_type={type(error).__name__}")
                        def record(message_id: str) -> list[ChatHistory]:
                            rows = []
                            if artifact is not None:
                                rows.append(ChatHistory(session_id=session_id, user_id=bot_name, user_name=bot_name,
                                                        content_type="bot", content=f"id: {message_id}\n[图片文件] {artifact.name} file_id={artifact.file_id}"))
                            rows.append(ChatHistory(session_id=session_id, user_id=bot_name, user_name=bot_name,
                                                    content_type="bot", content=f"id: {message_id}\n{tip}"))
                            return rows
                        publication = PublishedImage(workspace, artifact.file_id) if workspace and artifact else None
                        options = {"target": send_target} if send_target is not None else {}
                        receipt = await send_and_finalize(session, session_id, message, send_options=options, record=record,
                                                          publish=publication.publish if publication else None,
                                                          publication=publication.describe if publication else None,
                                                          recovery_enabled=outbound_identity is not None,
                                                          outbound_identity=outbound_identity)
                        if receipt.note:
                            logger.warning("关系变化消息已发送，但本地记录不完整")
                    except Exception as send_err:
                        logger.warning(f"发送好感度图片失败: {send_err}")

                tag_msg = ""
                if add_tags or remove_tags:
                    tag_msg = f"，标签变更(新增:{add_tags}, 移除:{remove_tags})"

                log_msg = (
                    f"好感度 {old_score}->{favorability}{tag_msg} (原因: {reason})"
                )
                logger.info(f"用户[{user_name}]画像更新: {log_msg}")

                return tool_success(
                    "impression_updated",
                    "用户画像已更新。",
                    data={
                        "old_score": old_score,
                        "score_change": final_change,
                        "favorability": favorability,
                        "tags": current_tags,
                    },
                    delivery_state="completed",
                )

            except Exception as error:
                logger.error(
                    "关系更新失败: "
                    f"error_type={type(error).__name__}\n{traceback.format_exc()}"
                )
                return tool_failure(
                    "impression_update_failed",
                    "用户画像更新失败。",
                    retryable=True,
                    delivery_state="not_attempted",
                )

    return update_user_impression
