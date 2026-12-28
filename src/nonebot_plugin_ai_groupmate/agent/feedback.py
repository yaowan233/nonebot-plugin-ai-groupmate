"""Group-local evidence following actual, confirmed autonomous messages."""

import json
import unicodedata
from datetime import datetime, timezone, timedelta
from contextvars import ContextVar
from dataclasses import dataclass

from nonebot import logger
from sqlalchemy import case, select, update
from sqlalchemy.exc import IntegrityError
from nonebot_plugin_orm import get_session

from ..model import InitiativePost, StructuredMessage
from .audience import excluded_senders
from ..participation import participation, delivery_context
from ..scheduled_tasks import utcnow
from ..message_metadata import is_reliable_platform_id

GroupKey = tuple[str, str]
FEEDBACK_WINDOW = timedelta(minutes=10)
RETENTION = timedelta(days=7)
OUTCOMES = {
    "quoted": "有人引用，不代表赞同",
    "continued": "有人顺着说了下去",
    "echo": "只见复读，可能是在玩",
    "unanswered": "聊天仍在继续，未见明确承接",
    "unknown": "反馈不足，不作判断",
    "unwelcome": "这次插话可能惹人不快，别重来，先让大家聊",
    "stopped": "有人明确要求停止",
}


# Set only for an ordinary observation turn. The recipient still comes from delivery_context.
post_context: ContextVar[str | None] = ContextVar("initiative_platform", default=None)


@dataclass(frozen=True)
class Feedback:
    at: datetime
    text: str
    outcome: str
    response: str = ""
    topic: str = ""


async def record_post(key: GroupKey, platform: str, message_id: str, text: str, *, now: datetime) -> None:
    if not is_reliable_platform_id(message_id) or not text.strip():
        return
    from .sharing import current_opening

    sent = participation.state(key).last_sent
    opening = current_opening.get()
    topic = ""
    if opening and (opening.diary.owner, opening.group, opening.platform) == (*key, platform):
        topic = opening.note.interest[:40]
    async with get_session() as db:
        db.add(InitiativePost(platform=platform, bot_id=key[0], session_id=key[1], message_id=message_id,
                              title=topic, excerpt=text.strip()[:180], opening=False, created_at=now))
        try:
            await db.commit()
        except IntegrityError:
            await db.rollback()
            return
    state = participation.state(key)
    if state.last_sent == sent:
        state.last_post_id = message_id


async def confirmed_text(group: str, message_id: str, text: str) -> None:
    source = post_context.get()
    delivery = delivery_context.get()
    if not source or not delivery or not delivery[1] or delivery[0][1] != group:
        return
    try:
        await record_post(delivery[0], source, message_id, text, now=utcnow())
    except Exception as error:
        # This happens after delivery. A bookkeeping error must never cause a retry.
        logger.warning(f"[主动发言] 记录回执失败 error_type={type(error).__name__}")


async def record_response(key: GroupKey, platform: str, *, reply_to: str | None = None,
                          stopped: bool = False, continued_by: str | None = None) -> None:
    """Accept only the chat policy's stop or an admitted continuation of the last send."""
    message_id = reply_to or participation.state(key).last_post_id
    if not message_id or (not stopped and not is_reliable_platform_id(continued_by)):
        return
    now = utcnow()
    try:
        async with get_session() as db:
            where = (
                InitiativePost.bot_id == key[0], InitiativePost.session_id == key[1],
                InitiativePost.platform == platform,
                InitiativePost.message_id == message_id,
                InitiativePost.created_at > now - FEEDBACK_WINDOW,
                InitiativePost.opening.is_(False),
                InitiativePost.created_at <= now,
            )
            if stopped:
                row = await db.scalar(select(InitiativePost).where(*where).with_for_update())
                if row:
                    row.stopped = True
                    row.engagement = {**(row.engagement or {}), "objection_at": now.isoformat()}
            else:
                await db.execute(update(InitiativePost).where(*where).values(continued_by=continued_by))
            await db.commit()
    except Exception as error:
        logger.warning(f"[主动发言] 记录反馈失败 error_type={type(error).__name__}")


def _compact(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _local(at: datetime) -> datetime:
    # StructuredMessage uses the machine's local clock, unlike initiative records.
    return at.replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None)


async def interjection_paused(key: GroupKey, platform: str, now: datetime) -> bool:
    """Honor an existing cooldown without extending it to normal conversation."""
    p = InitiativePost
    pause_cutoff = now - timedelta(hours=1)
    async with get_session() as db:
        return bool(await db.scalar(select(p.message_id).where(
            p.bot_id == key[0], p.session_id == key[1], p.platform == platform,
            p.created_at > now - RETENTION, p.created_at <= now, p.reaction == "unwelcome",
            (p.created_at > pause_cutoff) | (p.engagement["objection_at"].as_string() > pause_cutoff.isoformat()),
        ).limit(1)))


async def recent_feedback(key: GroupKey, platform: str, *, now: datetime | None = None,
                          shares_only: bool = False) -> list[Feedback]:
    """Use visible human replies and accepted continuations without a background model turn."""
    now = now or utcnow()
    results = []
    async with get_session() as db:
        query = select(InitiativePost).where(
            InitiativePost.bot_id == key[0], InitiativePost.session_id == key[1], InitiativePost.platform == platform,
            InitiativePost.created_at > now - RETENTION, InitiativePost.created_at <= now, InitiativePost.opening.is_(False),
        )
        if shares_only:
            query = query.where(InitiativePost.title != "")
        posts = (await db.scalars(query.order_by(InitiativePost.created_at.desc()).limit(7 if shares_only else 5))).all()
        if not posts:
            return []
        excluded = await excluded_senders(db, key, platform, _local(now))
        for post in posts:
            if post.stopped or post.reaction == "unwelcome":
                results.append(Feedback(post.created_at, post.excerpt, "stopped" if post.stopped else "unwelcome",
                                        topic=post.title))
                continue
            end = post.created_at + FEEDBACK_WINDOW
            m = StructuredMessage
            quoted = m.reply_to_id == post.message_id
            rows = (await db.scalars(select(m).where(
                m.platform == platform, m.scope == "group", m.bot_id == key[0], m.session_id == key[1],
                m.sender_kind == "user", m.sender_id.not_in(excluded),
                m.created_at > _local(post.created_at), m.created_at <= _local(min(now, end)),
                quoted | m.reply_to_id.is_(None),
            ).order_by(case((m.platform_id == post.continued_by, 0), (quoted, 1), else_=2),
                       m.created_at).limit(64))).all()
            other = 0
            echo = False
            response = ""
            outcome = "unknown"
            for row in rows:
                text = "".join(str(p.get("text", "")) for p in row.parts if p.get("type") == "text").strip()
                if not text or text.startswith(("!", "！", "/", "#", "?", "\\")):
                    continue
                if row.reply_to_id == post.message_id:
                    outcome, response = "quoted", text[:60]
                    break
                if any(p.get("type") == "mention" for p in row.parts):
                    continue
                if post.continued_by and row.platform_id == post.continued_by:
                    outcome, response = "continued", text[:60]
                    break
                compact = _compact(text)
                if len(compact) >= 3 and compact == _compact(post.excerpt):
                    echo = True
                else:
                    other += 1
            if outcome == "unknown":
                if echo:
                    outcome = "echo"
                elif now >= end and other >= 5:
                    outcome = "unanswered"
            results.append(Feedback(post.created_at, post.excerpt, outcome, response, post.title))
    return results


def feedback_context(history: list[Feedback]) -> str:
    if not history:
        return ""
    examples = [{"发出时间": _local(item.at).isoformat(timespec="minutes"),
                 "我的话": item.text, "反应": OUTCOMES[item.outcome],
                 **({"回应片段": item.response} if item.response else {})} for item in history]
    return ("\n本群最近的插话和反馈，仅供参考。无人接话就先听，明确叫停就放下。"
            "别照搬旧话，别根据少数反应推断全群喜好。\n" + json.dumps(examples, ensure_ascii=False))
