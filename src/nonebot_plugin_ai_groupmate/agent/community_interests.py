"""Reduce room-local evidence to ordinary concepts and outcomes of our own posts."""

import re
import asyncio
import unicodedata
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from itertools import chain, combinations
from collections import defaultdict
from dataclasses import dataclass
from importlib.resources import files

import jieba
from sqlalchemy import select
from nonebot_plugin_orm import get_session

from ..model import InitiativePost, StructuredMessage
from .audience import known_accounts, likely_automated
from .feedback import MEDIA, RETENTION, PARTICIPATION, recent_feedback
from ..runtime_config import get_runtime_config
from .public_diagnostics import contains_private_details
from ..structured_message import adapter_name
from ..cross_group_privacy import INTERNAL_TOPICS, topic_matches, contains_personal_data


@dataclass(frozen=True)
class Topic:
    """One discussion. Each term was used independently by at least two speakers."""

    terms: tuple[str, ...]
    question: str = ""
    score: float = 0

    def prompt(self) -> dict:
        context = {"讨论重点": self.terms, "有人提问": bool(self.question)}
        if self.question and self.question != "其他":
            context["提问方向"] = self.question
        return context

    def mentions(self, text: str) -> set[str]:
        plain = "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())
        return {term for term in self.terms if term in plain or topic_matches(term, text)}

    def matches(self, text: str) -> bool:
        return len(self.mentions(text)) == len(self.terms)

    def covers(self, page: dict) -> bool:
        return self.matches(page["title"] + " " + page["excerpt"])

    def sources(self, results: list[dict]) -> list[dict]:
        """Prefer complete matches. A partial match still needs evidence for the other term."""
        chosen = [row for row in results if self.covers(row)]
        if not chosen and len(self.terms) == 2:
            chosen = [row for row in results if self.mentions(row["title"] + " " + row["excerpt"])]
        return [dict(row, id=i) for i, row in enumerate(chosen, 1)]

    def quoted_equivalent(self, page: dict, word: str) -> bool:
        # The reader judges meaning. Check that its evidence is distinct and comes from this one source.
        return (len(word) >= 2 and not self.mentions(word)
                and not any(word in term for term in self.terms)
                and (word in page["title"] or word in page["excerpt"]))


def fits(query: str, topics: list[Topic], *, continuing: bool = False, page: dict | None = None) -> bool:
    """A new subject must fit one whole discussion, never an assortment of rooms."""
    if not topics:
        return True
    matched = set().union(*(topic.mentions(query) for topic in topics))
    if not matched:
        return continuing and not page
    return any(matched.issubset(topic.terms) and (continuing or topic.matches(query))
               and (not page or topic.covers(page)) for topic in topics)


@lru_cache(maxsize=1)
def _nouns() -> dict[str, float]:
    # Use the shipped dictionary only. Custom dictionaries can contain nicknames and local jargon.
    words = set()
    with files("jieba").joinpath("dict.txt").open(encoding="utf-8") as data:
        for line in data:
            word, freq, tag = line.split()
            if tag in {"n", "vn"} and 8 <= int(freq) <= 20000 and re.fullmatch(r"[\u3400-\u9fff]{2,4}", word):
                words.add(word)
    # Dictionary nouns include common fillers. Downrank by document frequency, not a topic list.
    with files("jieba").joinpath("analyse").joinpath("idf.txt").open(encoding="utf-8") as data:
        return {term: float(idf) for term, idf in (line.split() for line in data)
                if term in words and float(idf) >= 6}


def _question(text: str) -> str:
    """Keep the kind of question, never its wording or the speaker's circumstances."""
    for pattern, kind in (
        (r"为什么|为啥|什么原因|怎么会|怎么回事", "原因"),
        (r"哪个|哪种|哪款|怎么选|有啥区别|有什么区别", "比较选择"),
        (r"什么时候|多久|多长时间|几时", "时间"),
        (r"多少|几个|几次", "数量"),
        (r"怎么|如何|怎样", "做法"),
        (r"[?？]|吗[啊呢]?$|是不是|能不能|有没有", "其他"),
    ):
        if re.search(pattern, text):
            return kind
    return ""


def _discussion(rows: list[StructuredMessage], excluded: set[str], now: datetime) -> Topic | None:
    excluded = excluded | likely_automated(list(reversed(rows)))
    names = {r.sender_name.strip() for r in rows if r.sender_name.strip()}
    words = _nouns()
    turns: list[tuple[int, datetime, str, list[str], str]] = []
    seen = set()
    for position, row in enumerate(rows):
        if row.sender_id in excluded or row.reply_to_id or any(p.get("type") != "text" for p in row.parts):
            continue
        text = "".join(str(p.get("text", "")) for p in row.parts).strip()
        if (not 3 <= len(text) <= 180 or text.startswith(("/", "!", "！", "#", "?", "\\"))
                or re.search(r"[@＠:/\\]", text) or contains_private_details(text) or contains_personal_data(text)):
            continue
        normalized = "".join(c for c in text if c.isalnum())
        if normalized in seen:
            continue
        seen.add(normalized)
        terms = {word for word in jieba.cut(text, HMM=False) if word in words}
        # Known public categories also cover slang that would not be safe to export verbatim.
        labels = {label for label in INTERNAL_TOPICS if topic_matches(label, text)
                  and not any(topic_matches(label, term) for term in terms)}
        terms.update(labels)
        safe = sorted((term for term in terms if term != normalized and not contains_private_details(term)
                       and not any(term in name or name in term for name in names)),
                      key=lambda term: (-words.get(term, 0), term))[:8]
        if safe:
            turns.append((position, row.created_at, row.sender_id, safe, _question(text)))

    best = None
    for i, (start, at, _, first, _) in enumerate(turns):
        # Work in short stretches of conversation. Do not pair two independent discussions in a busy room.
        people: dict[str, set[str]] = defaultdict(set)
        nearby: dict[str, set[str]] = defaultdict(set)
        questions: dict[str, str] = {}
        together = set()
        for position, when, speaker, tokens, asked in turns[i:i + 20]:
            if position - start >= 20 or at - when > timedelta(minutes=6):
                break
            for token in tokens:
                people[token].add(speaker)
                if position - start < 6:
                    nearby[token].add(speaker)
                if asked and questions.get(token, "其他") == "其他":
                    questions[token] = asked
            together.update(combinations(sorted(tokens), 2))
        shared = sorted(term for term, users in people.items() if len(users) >= 2)
        # Participants alone cannot link two topics across intervening conversation.
        pairs = [(a, b) for a, b in combinations(shared, 2)
                 if (a, b) in together or len(nearby[a] & nearby[b]) >= 2]
        for key in chain(((term,) for term in shared), pairs):
            if not any(k in first for k in key):
                continue
            directions = [questions[k] for k in key if k in questions]
            asked = next((kind for kind in directions if kind != "其他"), "其他" if directions else "")
            support = min(5, min(len(people[term]) for term in key))
            specificity = sum(words.get(term, 6) for term in key) / len(key)
            score = 5 * (len(key) - 1) + support + bool(asked) + specificity / 2 - (now - at).total_seconds() / 21600
            if not best or score > best.score:
                best = Topic(key, asked, score)
    return best


async def _discussions(bot_id: str, platform: str, now: datetime) -> list[Topic]:
    from .. import _observation_enabled, _observation_schedule

    rooms = [key for key in reversed(_observation_schedule.watches)
             if key[0] == bot_id and _observation_enabled(key)][:8]
    if not rooms:
        return []
    m = StructuredMessage
    excluded = known_accounts(bot_id)
    samples = []
    async with get_session() as db:
        for key in rooms:
            rows = await db.scalars(select(m).where(
                m.platform == platform, m.scope == "group", m.session_id == key[1], m.bot_id == bot_id,
                m.sender_kind == "user", m.created_at > now - timedelta(days=1), m.created_at <= now,
            ).order_by(m.created_at.desc(), m.id.desc()).limit(240))
            samples.append((key, list(rows)))
    topics = []
    for key, messages in samples:
        topic = await asyncio.to_thread(_discussion, messages, excluded, now)
        if topic and _observation_enabled(key):
            topics.append(topic)
    topics.sort(key=lambda item: item.score, reverse=True)
    chosen: list[Topic] = []
    for topic in topics:
        if not any(set(topic.terms) <= set(previous.terms) for previous in chosen):
            chosen.append(topic)
    return chosen[:4]


async def _reactions(bot_id: str, platform: str, now: datetime, notes: list[dict]) -> list[dict]:
    from .. import _observation_enabled

    offered = {n["revision"]: i for i, n in enumerate(notes, 1) if n.get("offered") and n.get("revision")}
    if not offered:
        return []
    utc = datetime.fromtimestamp(now.timestamp(), timezone.utc).replace(tzinfo=None)
    p = InitiativePost
    async with get_session() as db:
        rows = (await db.execute(select(p.session_id, p.message_id, p.stopped, p.reaction, p.engagement).where(
            p.bot_id == bot_id, p.platform == platform, p.opening.is_(True),
            p.created_at > utc - RETENTION, p.created_at <= utc, p.engagement.is_not(None),
        ).order_by(p.created_at.desc()).limit(48))).all()
    result = []
    for room, message_id, stopped, reaction, engagement in rows:
        info = engagement or {}
        index = offered.get(info.get("public_revision"))
        if not index or not _observation_enabled((bot_id, room)):
            continue
        if stopped or reaction == "unwelcome":
            result.append({"进展编号": index, "反应": "被明确叫停" if stopped else "这次不受欢迎"})
        elif reaction == "continued" and info.get("messages"):
            # Recheck the evidence locally. Only categorical signals may enter the account notebook.
            events = await recent_feedback((bot_id, room), platform, now=utc, message_id=message_id)
            if not events or events[0].outcome != "continued" or not events[0].participants:
                continue
            event = events[0]
            result.append({"进展编号": index, "反应": PARTICIPATION.get(event.participation, "有人接着聊"),
                           "多人参与": event.participants >= 2, "有来回": event.turns >= 2,
                           **({"作品形式": MEDIA[event.medium]} if event.medium in MEDIA else {})})
    return result


async def hints(bot_id: str, bot: object, now: datetime, notes: list[dict]) -> tuple[list[Topic], list[dict]]:
    if not get_runtime_config().initiative_discovery_community_enabled:
        return [], []
    platform = adapter_name(bot)
    if platform == "unknown":
        return [], []
    concepts = await _discussions(bot_id, platform, now)
    reactions = await _reactions(bot_id, platform, now, notes)
    return (concepts, reactions) if get_runtime_config().initiative_discovery_community_enabled else ([], [])
