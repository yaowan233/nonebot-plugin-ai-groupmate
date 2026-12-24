"""Learn how one room starts talking, and who actually engaged with this bot.

Derived from bounded local history. Neither the account's public notebook nor
the search provider receives these samples or speaker identities.
"""

import statistics
from datetime import datetime, timedelta
from dataclasses import field, dataclass
from collections.abc import Sequence

from sqlalchemy import or_, select, union_all
from nonebot_plugin_orm import get_session

from ..model import InitiativePost, StructuredMessage
from .audience import known_accounts, likely_automated
from .feedback import RETENTION, PARTICIPATION, _local, _compact, post_targets, linked_response, engagement_depth
from ..observation import OPENING_PAUSE, MIN_OPENING_PAUSE, RECENT_ACTIVITY_SECONDS
from ..scheduled_tasks import utcnow

RECENT_LIMIT = 768
HOUR = timedelta(hours=1)
LONG_PAUSE = timedelta(seconds=RECENT_ACTIVITY_SECONDS)


@dataclass
class GroupLife:
    style: dict = field(default_factory=dict)
    contacts: list[dict] = field(default_factory=list)
    present: set[str] = field(default_factory=set)
    recent: set[str] = field(default_factory=set)
    preceding: set[str] = field(default_factory=set)
    speakers: dict[str, str] = field(default_factory=dict, repr=False)
    active_days: int = 0
    restarts: int = 0
    quick_turns: int = 0
    latest_id: str | None = None
    pauses: dict[str, int] = field(default_factory=dict)
    vocabulary: dict[str, set[str]] = field(default_factory=dict, repr=False)

    def relevance(self, topic: str) -> int:
        """Local tie-break only. A text match can never authorize a post."""
        terms = _fragments(topic)
        matches = sum(bool(terms & words) for words in self.vocabulary.values())
        return min(matches, 2)

    def interest(self, title: str) -> int:
        here = [c for c in self.contacts if c["话题"] == title and c["发言人"] in self.present]
        return max((2 if c.get("展开") or c.get("参与") else 1 for c in here), default=0) if title else 0

    def familiar(self, title: str) -> bool:
        return bool(self.interest(title))

    def audience(self, evidence: Sequence[str]) -> int:
        """Compare local opportunities, without assuming message history is online status."""
        people = {self.speakers[mid] for mid in evidence if mid in self.speakers}
        return min(2, len(people & self.recent)) + int(bool(people & self.present))

    def suitable(self, seconds: float) -> bool:
        if seconds > RECENT_ACTIVITY_SECONDS:
            return self.active_days >= 2 and self.restarts > 0
        if seconds < OPENING_PAUSE:
            return self.quick_turns >= 3
        if not self.recent and len(self.present) >= 2:
            # Several people were here, but the exchange has since died away.
            return False
        return True

    def context(self, seconds: float | None = None) -> dict:
        return {
            "本群开口习惯": self.style, "以往这个时段有活动的天数": self.active_days,
            "以往这个时段长时间安静后开口的次数": self.restarts,
            "近五分钟发言人数": len(self.recent), "此前五分钟发言人数": len(self.preceding),
            "近五分钟发过言": sorted(self.recent),
            "近十五分钟说过话": sorted(self.present), "曾接过我的话（引用不代表赞同）": self.contacts,
            **({"本群已安静秒数": int(seconds)} if seconds is not None else {}),
        }


def _text(row: StructuredMessage) -> str:
    return "".join(str(part.get("text", "")) for part in row.parts if part.get("type") == "text").strip()


def _fragments(text: str) -> set[str]:
    value = _compact(text[:300])
    return {value[i:i + 3] for i in range(len(value) - 2) if not value[i:i + 3].isdigit()}


def _ordinary(row: StructuredMessage) -> bool:
    return not _text(row).startswith(("!", "！", "/", "#", "?", "\\")) and bool(_shape(row))


def _shape(row: StructuredMessage) -> str:
    types = {part.get("type") for part in row.parts}
    words = _text(row)
    return (("引用+" if row.reply_to_id else "") + ("图+" if types & {"image", "mface", "face", "video"} else "")
            + (f"{len(words)}字" if words else "")).rstrip("+")


def _directed(row: StructuredMessage) -> bool:
    return bool(row.reply_to_id) or any(p.get("type") == "mention" for p in row.parts)


def _past_hours(rows: Sequence[StructuredMessage], now: datetime) -> tuple[int, int]:
    """Count prior daily windows, including when one window straddles midnight."""
    days: set[int] = set()
    starts = 0
    for i, row in enumerate(rows):
        age = now - row.created_at
        day = round(age / timedelta(days=1))
        if day < 1 or abs(age - timedelta(days=day)) > HOUR:
            continue
        days.add(day)
        if i and not _directed(row) and row.created_at - rows[i - 1].created_at > LONG_PAUSE:
            starts += 1
    return len(days), starts


def observe(rows: Sequence[StructuredMessage], posts: Sequence[InitiativePost], replies: Sequence[StructuredMessage],
            now: datetime, aliases: dict[str, str], prior_hours: Sequence[StructuredMessage] | None = None) -> GroupLife:
    """Rows are ordered by local time. Replies have a separate lookback even in busy groups."""
    life = GroupLife(latest_id=rows[-1].platform_id if rows else None)

    def person(row: StructuredMessage) -> str:
        return aliases.setdefault(row.sender_id, f"群友{len(aliases) + 1}")

    starts: list[int] = []
    life.active_days, life.restarts = _past_hours(prior_hours if prior_hours is not None else rows, now)
    count_quotes = 0
    for i, row in enumerate(rows):
        at = row.created_at
        life.speakers[row.platform_id] = person(row)
        if i >= len(rows) - 80 and not _directed(row):
            life.vocabulary.setdefault(person(row), set()).update(_fragments(_text(row)))
        if at >= now - LONG_PAUSE:
            life.present.add(person(row))
            if at >= now - timedelta(minutes=5):
                life.recent.add(person(row))
            elif at >= now - timedelta(minutes=10):
                life.preceding.add(person(row))
        count_quotes += int(bool(row.reply_to_id))
        if not i or _directed(row):
            continue
        gap = (at - rows[i - 1].created_at).total_seconds()
        if gap >= OPENING_PAUSE:
            starts.append(i)
            life.pauses[row.platform_id] = int(gap)
        elif gap >= MIN_OPENING_PAUSE and row.sender_id != rows[i - 1].sender_id:
            life.quick_turns += 1
    lengths = [len(t) for i in starts if (t := _text(rows[i]))]
    shapes = []
    for i in starts[-6:]:
        parts = [_shape(rows[i])]
        for other in rows[i + 1:i + 3]:
            if other.sender_id != rows[i].sender_id or other.created_at - rows[i].created_at > timedelta(seconds=15):
                break
            parts.append(_shape(other))
        shapes.append(" → ".join(parts))
    recent = []
    for i in range(max(0, len(rows) - 6), len(rows)):
        row = rows[i]
        interval = f"隔{int((row.created_at - rows[i - 1].created_at).total_seconds())}秒 " if i else ""
        recent.append(f"{interval}{person(row)} {_shape(row)}")
    life.style = {"样本数": len(rows), "引用条数": count_quotes, "停顿后首条数": len(starts),
                  "首条有字时的字数中位数": statistics.median(lengths) if lengths else None,
                  "最近首条和连发形式": shapes, "近期发言顺序": recent}

    accepted = {p.message_id: p for p in posts if not p.stopped and p.reaction not in {"unwelcome", "answer"}
                and (p.reaction != "unknown" or p.continued_by)}
    continued = {p.continued_by: p for p in accepted.values() if p.continued_by}
    for p in accepted.values():
        if p.reaction == "continued":
            continued.update(dict.fromkeys((p.engagement or {}).get("messages", []), p))
    quoted = {target: p for p in accepted.values() for target in post_targets(p)}
    by_post: dict[str, list[StructuredMessage]] = {}
    by_id = {r.platform_id: r for r in replies}
    active = {}
    for row in replies:
        if match := continued.get(row.platform_id):
            if not linked_response(match, row, by_id):
                continue
            by_post.setdefault(match.message_id, []).append(row)
            kind = (match.engagement or {}).get("participation", "")
            if (match.reaction == "continued" and kind in PARTICIPATION
                    and row.platform_id == (match.engagement or {}).get("participant_message", match.continued_by)
                    and _ordinary(row) and _text(row)):
                active[match.message_id, row.sender_id] = PARTICIPATION[kind]
    discussed = {key for key, items in by_post.items() if engagement_depth(items)[1] > 1}
    seen = set()
    for row in replies:
        post = continued.get(row.platform_id) or (quoted.get(row.reply_to_id) if row.reply_to_id else None)
        if not post or not linked_response(post, row, by_id):
            continue
        if post.reaction == "continued" and continued.get(row.platform_id) is not post:
            continue
        text = _compact(_text(row))
        if not text or not _ordinary(row) or text == _compact(post.excerpt) or (row.sender_id, post.message_id) in seen:
            continue
        seen.add((row.sender_id, post.message_id))
        activity = active.get((post.message_id, row.sender_id))
        life.contacts.append({"发言人": person(row), "话题": post.title or post.excerpt[:40],
                              **({"参与": activity} if activity else {}),
                              "展开": post.message_id in discussed,
                              "时间": row.created_at.isoformat(timespec="minutes"),
                              "行为": "引用" if row.reply_to_id else "接话"})
        if len(life.contacts) >= 12:
            break
    return life


async def group_life(bot_id: str, group: str, platform: str, aliases: dict[str, str] | None = None,
                     *, silence_seconds: float | None = None) -> GroupLife:
    now = utcnow()
    local_now = _local(now)
    m = StructuredMessage
    scope = (m.platform == platform, m.bot_id == bot_id, m.scope == "group", m.session_id == group,
             m.sender_kind == "user", m.sender_id.not_in(known_accounts(bot_id)),
             m.created_at > _local(now - RETENTION), m.created_at <= local_now)
    prior_hours = None
    async with get_session() as db:
        posts = (await db.scalars(select(InitiativePost).where(
            InitiativePost.bot_id == bot_id, InitiativePost.session_id == group, InitiativePost.platform == platform,
            InitiativePost.created_at > now - RETENTION, InitiativePost.created_at <= now,
        ).order_by(InitiativePost.opening.desc(), InitiativePost.created_at.desc()).limit(40))).all()
        rows = (await db.scalars(select(m).where(*scope).order_by(m.created_at.desc(), m.id.desc()).limit(RECENT_LIMIT))).all()
        excluded = likely_automated(list(reversed(rows)))
        if len(rows) == RECENT_LIMIT and silence_seconds and silence_seconds > RECENT_ACTIVITY_SECONDS:
            # Busy groups can fill the entire sample in one morning. Take the
            # start of each earlier window, including a lead-in to detect gaps.
            windows = []
            for day in range(1, RETENTION.days):
                at = local_now - timedelta(days=day)
                batch = select(m.id).where(*scope, m.created_at.between(at - HOUR - LONG_PAUSE, at + HOUR))
                windows.append(select(batch.order_by(m.created_at, m.id).limit(64).subquery().c.id))
            history = await db.scalars(select(m).where(m.id.in_(union_all(*windows))).order_by(m.created_at, m.id))
            prior_hours = [r for r in history if r.sender_id not in excluded and _ordinary(r)]
        selected = {p.continued_by for p in posts if p.continued_by}
        for p in posts:
            selected.update((p.engagement or {}).get("messages", []))
        replies = (await db.scalars(select(m).where(*scope, or_(
            m.reply_to_id.in_([target for p in posts for target in post_targets(p)]), m.platform_id.in_(selected),
        )).order_by(m.created_at.desc()).limit(64))).all() if posts else []
    ordinary = [r for r in reversed(rows) if r.sender_id not in excluded and _ordinary(r)]
    return observe(ordinary, posts, [r for r in replies if r.sender_id not in excluded], local_now,
                   aliases if aliases is not None else {}, prior_hours)
