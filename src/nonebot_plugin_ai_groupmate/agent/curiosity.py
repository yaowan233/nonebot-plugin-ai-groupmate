"""Account-local, read-only exploration. No chat history, outbound tools or recipient here."""
import re
import uuid
import asyncio
import hashlib
import sqlite3
import unicodedata
from typing import Literal, TypeVar, NamedTuple
from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing
from collections.abc import Callable, Sequence, Awaitable

from pydantic import Field, BaseModel, ConfigDict

from .reading import Page, Fetch, link, site, alternate
from .reading_media import Perceive, image_preview, inspect_media, observe_media
from .subscriptions import Search, Source, Unavailable, digest, options, results, video_id, read_item, failure_code
from .image_downloads import MAX_IMAGE_RESULTS, ranked_images

T = TypeVar("T")
Choose = Callable[[dict], Awaitable[dict]]
ImageSearch = Callable[[str, Callable[[], bool]], Awaitable[list[dict]]]
Taste = Literal["like", "mixed", "dislike", "curious"]


def terms(value: str) -> set[str]:
    """Small local index, including bigrams for scripts without word spaces."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    words = set(re.findall(r"[a-z0-9][a-z0-9_+-]{2,}", normalized))
    words.update(w.casefold() for w in re.findall(r"\b[A-Z]{2}\b", value, re.ASCII))
    for token in re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]{2,}", normalized):
        words.update(token[i:i+2] for i in range(len(token) - 1))
    return words


def mentions(text: str, subject: str) -> bool:
    """A whole concept or several parts of it, never one fragment of a longer term."""
    label = unicodedata.normalize("NFKC", subject).casefold().strip()
    if len(label) < 2:
        return False
    normalized = unicodedata.normalize("NFKC", text).casefold()
    if label in normalized and (not label.isascii() or
                                re.search(r"(?<![a-z0-9])" + re.escape(label) + r"(?![a-z0-9])", normalized)):
        return True
    keys = terms(label)
    hits = keys & terms(text)
    return len(hits) >= 2 and 2 * len(hits) >= len(keys)


class StartingPoint(NamedTuple):
    subject: str
    aspect: str

    def fits(self, query: str) -> bool:
        return mentions(query, self.subject) or (
            mentions(query, self.aspect) and bool(terms(self.subject) & terms(query)))


class ChatInterest(BaseModel):
    """One private choice by the replying model. Only point() may reach the reader."""

    at: int
    room: str
    subject: str
    aspect: str
    after: int = 0
    attempts: int = 0
    follow_up: str = ""

    def point(self) -> StartingPoint:
        return StartingPoint(self.subject, self.aspect)

    def active(self, now: int) -> bool:
        return 0 <= now - self.at < 7 * 86400


class Visit(BaseModel):
    at: int
    action: str
    label: str = ""
    url: str = ""
    guided: bool = False
    look_for: str = ""


class Note(BaseModel):
    at: int
    url: str
    title: str
    detail: str
    reaction: str
    interest: str
    share: bool
    basis: str = "网页正文"
    taste: Taste = "curious"
    next_idea: str = ""
    angle: str = ""

    @property
    def identity(self) -> str:
        return hashlib.sha256(f"{self.url}\n{self.detail}".encode()).hexdigest()[:32]

    def public(self) -> dict:
        return self.model_dump(exclude={"next_idea"})


class Review(BaseModel):
    room: str
    identity: str
    at: int
    action: str
    after: int
    topic: str = ""
    feedback: str = ""


class Journal(BaseModel):
    wake: int = 0
    next_idea: str = ""
    lease: str = ""
    until: int = 0
    day: int = 0
    sessions: int = 0
    media_attempts: int = 0  # Persisted field name. Only completed observations count.
    poll_after: dict[str, int] = Field(default_factory=dict)
    history: list[Visit] = Field(default_factory=list)
    notes: list[Note] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    inbox: list[dict] = Field(default_factory=list)
    reviews: list[Review] = Field(default_factory=list)
    interests: list[ChatInterest] = Field(default_factory=list)

    def remember(self, interest: ChatInterest) -> None:
        # A busy room cannot fill the whole queue or repeatedly reset a retry delay.
        now = interest.at
        self.interests = [i for i in self.interests if i.at > now or i.active(now)]
        same_room = [i for i in self.interests if i.room == interest.room]
        if any(i.point() == interest.point() for i in same_room):
            return
        if len(same_room) >= 3:
            self.interests.remove(same_room[0])
        self.interests = self.interests[-23:] + [interest]
        if self.wake > now + 1800:
            self.wake = now + 1800

    def next_interest(self, now: int, room_allowed: Callable[[str], bool]) -> ChatInterest | None:
        eligible = [i for i in self.interests if i.active(now) and i.after <= now and room_allowed(i.room)]
        # New conversations get first chance. Periodically make space for a
        # question the reader chose to pursue after actually reading something.
        session = self.sessions + 1 if self.day == now // 86400 else 1
        continuing = session % 4 == 0
        return max(eligible, key=lambda i: (bool(i.follow_up) == continuing, -i.attempts, i.at), default=None)

    def finish_interest(self, interest: ChatInterest, now: int, *, follow_up: str, after: int, retry: bool) -> None:
        # Work against the current version. Other replies can arrive while
        # a page is loading and an evicted interest must not be resurrected.
        self.interests = [i for i in self.interests if i.at > now or i.active(now)]
        if interest in self.interests:
            self.interests.remove(interest)
            if follow_up:
                self.interests.append(
                    interest.model_copy(
                        update={
                            "after": after,
                            "attempts": 0,
                            "follow_up": follow_up,
                        }
                    )
                )
            elif retry and interest.attempts == 0:
                self.interests.append(interest.model_copy(update={"after": now + 3600, "attempts": 1}))

    def due_sources(self, now: int) -> list[Source]:
        """One slot per publisher. All public topic searches share the search slot."""
        due: dict[str, Source] = {}
        for source in sorted(self.sources, key=lambda s: s.due):
            if source.due > now:
                break
            host = site(source.url)
            if self.poll_after.get(host, 0) <= now:
                due.setdefault(host, source)
        return list(due.values())[:3]

    def defer_polls(self, source: Source, now: int) -> None:
        self.poll_after = {host: after for host, after in self.poll_after.items() if after > now}
        if source.url:
            self.poll_after[site(source.url)] = now + 1800

    def next_slot(self, daily: int) -> int:
        if self.sessions >= daily:
            return (self.day + 1) * 86400
        # Spread subscriptions over the UTC day, allowing late starts to catch up.
        return self.day * 86400 + (self.sessions * 86400 // (daily + 1) if self.sources else 0)

    def ready(self, now: int, daily: int) -> bool:
        return now >= max(self.until, self.next_slot(daily)) and (self.wake <= now or bool(self.due_sources(now)))

    def receive(self, source: Source, entries: list[dict], now: int) -> None:
        mine = {r["identity"] for r in self.inbox if r["source"] == source.key}
        videos = {video_id(r["url"]) for r in self.inbox}
        videos.update(self.recent_videos(now))
        for entry in entries:
            bid = video_id(entry["url"])
            if entry["identity"] not in mine and not (bid and bid in videos):
                self.inbox.append({**entry, "source": source.key, "received": now, "kind": source.kind})
                mine.add(entry["identity"])
                videos.add(bid)
        if len(self.inbox) > 64:
            keep = {id(row) for row in alternate(reversed(self.inbox), lambda r: site(r["url"]))[:64]}
            self.inbox = [r for r in self.inbox if id(r) in keep]

    def recent_videos(self, now: int) -> set[str]:
        return {bid for v in self.history if v.action in ("read", "revisit") and now - v.at < 7 * 86400
                and (bid := video_id(v.url))}

    def recent_sites(self, now: int) -> dict[str, list[int]]:
        times: dict[str, list[int]] = {}
        for visit in reversed(self.history):
            if visit.action in ("read", "read_failed", "revisit") and 0 <= now - visit.at < 86400:
                times.setdefault(site(visit.url), []).append(visit.at)
        return times

    def available(self, rows: list[dict], now: int) -> list[dict]:
        sites = self.recent_sites(now)
        last = next(iter(sites), "")
        allowed = {host for host, dates in sites.items() if len(dates) < 2 and now - dates[0] >= 7200}
        choices = [r for r in rows if site(r["url"]) not in sites or site(r["url"]) in allowed]
        # Save the last platform for later when other options exist.
        others = [r for r in choices if site(r["url"]) != last]
        if others and last and now - sites[last][0] < 43200:
            choices = others
        return alternate(sorted(choices, key=lambda r: len(sites.get(site(r["url"]), ()))), lambda r: site(r["url"]))

    def pending(self, now: int) -> list[dict]:
        self.inbox = [r for r in self.inbox if now - r["received"] < 7 * 86400]
        batch: list[dict] = []
        counts: dict[str, int] = {}
        for row in self.available(self.inbox, now):
            key = row["source"]
            if counts.get(key, 0) < 6:
                counts[key] = counts.get(key, 0) + 1
                batch.append(row)
            if len(batch) >= 12:
                break
        return batch

    def can_review(self, now: int) -> bool:
        return (not any(r.at > now - 600 for r in self.reviews)
                and sum(r.at >= now // 86400 * 86400 for r in self.reviews) < 12)

    def taste_history(self, now: int) -> dict[str, dict[int, str]]:
        days: dict[str, dict[int, str]] = {}
        for note in self.notes:
            if 0 <= now - note.at < 90 * 86400 and note.taste != "dislike":
                days.setdefault(note.interest.casefold(), {})[note.at // 86400] = note.reaction
        return dict(sorted(days.items(), key=lambda row: -len(row[1]))[:20])

    def tastes(self, now: int) -> dict[str, int]:
        return {name: len(dates) for name, dates in self.taste_history(now).items()}

    def preferences(self, now: int) -> dict[str, list[str]]:
        """Recall how a taste changed, even when recent reading has moved on."""
        return {name: [days[min(days)], days[max(days)]]
                for name, days in list(self.taste_history(now).items())[:4] if len(days) > 1}

    def impressions(self, now: int) -> list[dict]:
        latest = {}
        for note in reversed(self.notes):
            if 0 <= now - note.at < 90 * 86400:
                latest.setdefault(note.interest.casefold(), {
                    "interest": note.interest, "taste": note.taste, "reaction": note.reaction, "detail": note.detail,
                })
        return list(latest.values())[:12]

    def leads(self, now: int) -> list[str]:
        """Resurface unresolved personal ideas without turning them into scheduled work."""
        ideas: dict[str, str] = {}
        for note in reversed(self.notes):
            if 0 <= now - note.at < 30 * 86400:
                ideas.setdefault(note.interest.casefold(), note.next_idea)
        pool = list(dict.fromkeys(filter(None, ideas.values())))
        if len(pool) <= 4:
            return pool
        offset = (now // 86400 + self.sessions) % len(pool)
        return (pool + pool)[offset:offset+4]

    def pick(self, queries: list[str], hints: Sequence[str], now: int,
             points: Sequence[StartingPoint] = ()) -> str:
        # Never splice a chat fragment into a query. A past favourite can only
        # break ties among queries that actually follow a starting point.
        def signature(q: str) -> tuple[str, ...]:
            return tuple(sorted(unicodedata.normalize("NFKC", q).casefold().split()))

        recent = {signature(v.label) for v in self.history if v.action in ("search", "image_search") and now - v.at < 86400}
        options = [q.strip() for q in queries if 2 <= len(q.strip()) <= 100 and signature(q) not in recent
                   and not re.search(r"@|://|www\.|\[CQ:|\d{8,}|[\x00-\x1f]|(?:token|password|key)\s*=",
                                     unicodedata.normalize("NFKC", q), re.I)]
        local = terms(" ".join(hints))
        if points:
            options = [q for q in options if any(point.fits(q) for point in points)]
        elif local:
            options = [q for q in options if terms(q) & local]
        tastes = [(terms(name), weight) for name, weight in self.tastes(now).items()]
        avoid = [terms(i["interest"]) for i in self.impressions(now) if i["taste"] == "dislike"]

        def priority(q: str) -> float:
            tokens = terms(q)
            fit = len(tokens & local) / max(1, len(tokens))
            familiar = max((min(days, 4) for topic, days in tastes if topic & tokens), default=0)
            # Reserve a fraction of visits for less familiar interests.
            novelty = self.sessions % 4 == 0
            both = any(mentions(q, p.subject) and mentions(q, p.aspect) for p in points)
            return 2 * both + fit + (-familiar if novelty else familiar / 3) - 2 * any(t & tokens for t in avoid)

        return max(options, key=priority, default="")

    def log(self, now: int, action: str, label: str = "", url: str = "", *,
            guided: bool = False, look_for: str = "") -> None:
        event = Visit(at=now, action=action, label=label[:160], url=url, guided=guided, look_for=look_for)
        self.history = self.history[-199:] + [event]


class Diary:
    """Bounded private state. Commit a claim before any network call, never hold a lock over I/O."""
    def __init__(self, root: Path, owner: str):
        self.owner = owner
        self.path = root / "exploration.sqlite3"

    def _access(self, change: Callable[[Journal], T]) -> T:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS diaries(owner TEXT PRIMARY KEY, data TEXT NOT NULL)")
            row = db.execute("SELECT data FROM diaries WHERE owner=?", (self.owner,)).fetchone()
            state = Journal.model_validate_json(row[0]) if row else Journal()
            result = change(state)
            data = state.model_dump_json()
            if not row or row[0] != data:
                db.execute("INSERT OR REPLACE INTO diaries VALUES(?,?)", (self.owner, data))
            return result

    async def edit(self, change: Callable[[Journal], T]) -> T:
        return await asyncio.to_thread(self._access, change)

    async def read(self) -> Journal:
        reports = await self.reports(self.path.parent, self.owner)
        return reports[0][1] if reports else Journal()

    @staticmethod
    async def reports(root: Path, owner: str | None = None) -> list[tuple[str, Journal]]:
        def load() -> list[tuple[str, Journal]]:
            path = root / "exploration.sqlite3"
            if not path.is_file():
                return []
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=3)) as db:
                if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='diaries'").fetchone():
                    return []
                sql = "SELECT owner, data FROM diaries"
                rows = (db.execute(sql + " WHERE owner=?", (owner,)) if owner is not None
                        else db.execute(sql + " ORDER BY owner"))
                return [(row[0], Journal.model_validate_json(row[1])) for row in rows]

        return await asyncio.to_thread(load)

    async def reserve(self, room: str, note: Note, now: int, limit: int, *, review_at: int | None = None) -> bool:
        """Spend a slot before transport. Even a lost receipt must not prompt another send."""
        def lock() -> bool:
            with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT data FROM diaries WHERE owner=?", (self.owner,)).fetchone()
                book = Journal.model_validate_json(row[0]) if row else Journal()
                if note not in book.notes or not note.share:
                    return False
                if review_at is not None and not any(
                    r.at == review_at and r.identity == note.identity and r.room == room and r.action == "open"
                    for r in book.reviews
                ):
                    return False
                db.execute("CREATE TABLE IF NOT EXISTS sent(owner TEXT, room TEXT, url TEXT, at INTEGER)")
                db.execute("DELETE FROM sent WHERE at < ?", (now - 30 * 86400,))
                used, = db.execute("SELECT COUNT(*) FROM sent WHERE owner=? AND at>=?",
                                   (self.owner, now // 86400 * 86400)).fetchone()
                if used >= limit or db.execute(
                    "SELECT 1 FROM sent WHERE url=? OR (room=? AND at>?) OR (owner=? AND at>?) LIMIT 1",
                    (note.url, room, now - 86400, self.owner, now - 3600),
                ).fetchone():
                    return False
                db.execute("INSERT INTO sent VALUES(?,?,?,?)", (self.owner, room, note.url, now))
                return True

        return await asyncio.to_thread(lock)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    action: Literal["search", "read", "original", "inspect", "revisit", "follow", "unfollow", "reschedule", "save", "private", "rest"]
    queries: list[str] = Field(default_factory=list, max_length=4)
    medium: Literal["web", "image"] = "web"
    look_for: str = Field(default="", max_length=100)
    item: int = 0
    alternatives: list[int] = Field(default_factory=list, max_length=4)
    interest: str = Field(default="", max_length=40)
    detail: str = Field(default="", max_length=140)
    reaction: str = Field(default="", max_length=140)
    taste: Taste = "curious"
    angle: str = Field(default="", max_length=120)
    share: bool = False
    minutes: int = Field(default=180, ge=30, le=4320)
    next_idea: str = Field(default="", max_length=140)


def _image_items(images: list[dict]) -> list[dict]:
    items = []
    for image in images[:MAX_IMAGE_RESULTS]:
        url = link(image["url"])
        if url:
            items.append({"url": link(image.get("source_url", "")) or url,
                          "kind": "图片", "title": image.get("description", "")[:130],
                          "image_url": url})
    return items


async def _pick_image(items: list[dict], decision: Decision, attempted: list[str],
                      fetch: Fetch, allowed: Callable[[], bool]) -> tuple[str, str, list[dict], str]:
    # Only this search's already filtered items are eligible. Never take a URL from a decision.
    sources: dict[str, str] = {}
    for index in [decision.item, *decision.alternatives, *range(1, len(items) + 1)]:
        if 1 <= index <= len(items):
            item = items[index - 1]
            if (url := item.get("image_url")) and url not in attempted:
                sources.setdefault(url, item["url"])

    async def active() -> bool:
        return allowed()

    async def load(url: str) -> tuple[list[dict], str]:
        return await image_preview(url, fetch, "检索图片")

    ready = await ranked_images(list(sources), load, active=active, source="browse", attempts=attempted)
    if not ready:
        raise Unavailable("images_unavailable")
    winner, (blocks, basis) = next(iter(ready.items()))
    return winner, sources[winner], blocks, basis


async def explore(diary: Diary, *, now: int, choose: Choose, search: Search, fetch: Fetch,
                  search_images: ImageSearch | None = None,
                  hints: Sequence[str] = (), rsshub: str = "", max_sources: int = 12,
                  room_allowed: Callable[[str], bool] | None = None,
                  perceive: Perceive | None = None, daily_media: int = 2,
                  daily: int = 4, allowed: Callable[[], bool] = lambda: True) -> bool:
    token = uuid.uuid4().hex
    interest: ChatInterest | None = None
    read_focus = False
    follow_up = ""
    tried = False

    def claim(state: Journal) -> Journal | None:
        nonlocal interest
        if not state.ready(now, daily):
            return None
        if room_allowed is not None:
            interest = state.next_interest(now, room_allowed)
            if not interest and not state.due_sources(now) and not state.pending(now):
                return None
        if state.day != now // 86400:
            state.day, state.sessions, state.media_attempts = now // 86400, 0, 0
        state.lease, state.until = token, now + 240
        state.sessions += 1
        return state

    if not allowed() or (book := await diary.edit(claim)) is None:
        return False

    async def run() -> None:
        nonlocal read_focus, follow_up, tried
        searches = 0
        for source in book.due_sources(now):
            if not allowed():
                break
            if source.kind == "topic":
                searches += 1
            book.defer_polls(source, now)
            try:
                updates = await source.poll(fetch, now, search=search, rsshub=rsshub)
                book.receive(source, updates, now)
                book.log(now, "poll", str(len(updates)), source.label)
            except Exception as error:
                source.failed(now, error)
                book.log(now, "feed_failed", source.error, source.label)
        items = book.pending(now)
        if (not items and book.wake > now) or (room_allowed is not None and not interest and not items):
            if not searches:
                book.sessions -= 1
            return
        book.wake = now + 10800
        points = [interest.point()] if interest else []
        if room_allowed is not None:
            book.next_idea = interest.follow_up if interest else ""

        def still_allowed() -> bool:
            return allowed() and (interest is None or room_allowed is None or room_allowed(interest.room))

        page: Page | None = None
        topic: Source | None = None
        image_query = ""
        image_attempts: list[str] = []
        can_inspect = perceive is not None and book.media_attempts < daily_media
        for remaining in range(6, 0, -1):
            if not still_allowed():
                return
            tried = True
            can_search_images = can_inspect and search_images is not None and len(image_attempts) < MAX_IMAGE_RESULTS
            follows = options(page, items, topic, book.sources)
            observation = {
                "now_utc": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                "remaining": remaining, "next_idea": book.next_idea,
                "starting_points": [p._asdict() for p in points],
                "has_read": read_focus,
                "can_search_images": bool(can_search_images and searches < 2 and (points or read_focus or room_allowed is None)),
                "sources": [s.describe() for s in book.sources],
                "slots": max(0, max_sources - len(book.sources)),
                "follows": [s.describe() for s in follows], "searches_left": 2 - searches,
                "tastes": book.tastes(now), "preferences": book.preferences(now),
                "recent_sites": {k: len(v) for k, v in book.recent_sites(now).items()},
                "impressions": book.impressions(now), "leads": book.leads(now),
                "notes": [n.model_dump() for n in book.notes[-6:]],
                "recent": [v.model_dump() for v in book.history[-8:]],
                "items": [{k: v for k, v in row.items() if k not in ("excerpt", "source", "image_url")} for row in items],
                "page": {**vars(page), "media": [{"kind": m.kind, "label": m.label}
                                                 for m in page.media if can_inspect]} if page else None,
            }
            decision = Decision.model_validate(await choose(observation))
            if not still_allowed():
                return
            if remaining == 6 and items and not points:
                # A guided round must not silently consume unrelated subscriptions.
                book.inbox = [row for row in book.inbox if row not in items]
            action = decision.action
            if action == "rest":
                book.wake = now + decision.minutes * 60
                follow_up = decision.next_idea if read_focus or room_allowed is None else ""
                book.next_idea = follow_up
                book.log(now, action, follow_up)
                return
            if room_allowed is not None and not interest and not read_focus and action in ("search", "revisit"):
                book.log(now, "rejected", "先读本轮订阅更新")
                continue
            if action == "search" and searches < 2 and decision.queries:
                if decision.medium == "image" and not can_search_images:
                    book.log(now, "rejected", "本轮无法继续搜图，可改读网页或休息")
                    continue
                query = book.pick(decision.queries, hints, now, points)
                if not query:
                    book.log(now, "rejected", "请换个与起点相关的新检索词" if points else "duplicate or invalid query")
                    continue
                searches += 1
                image_query = query if decision.medium == "image" else ""
                if image_query and search_images is not None:
                    found = _image_items(await search_images(query, still_allowed))
                    topic = None
                else:
                    found = results(await search(query))
                    topic = Source(kind="topic", query=query, minutes=1440, seen=[digest(i["url"]) for i in found])
                seen = book.recent_videos(now)
                items = book.available([r for r in found if video_id(r["url"]) not in seen], now)
                book.log(now, "image_search" if image_query else action, query, guided=bool(points), look_for=decision.look_for)
                page = None
            elif ((action == "read" and 1 <= decision.item <= len(items))
                  or (action == "revisit" and 1 <= decision.item <= len(observation["notes"]))):
                selected = items if action == "read" else observation["notes"]
                item = selected[decision.item - 1]
                image_url = item.get("image_url") if action == "read" and image_query else None
                from_search = action == "read" and (topic is not None or bool(image_url))
                if points and not from_search and not any(point.fits(item.get("title", "")) for point in points):
                    book.log(now, "rejected", "请从本轮起点出发，或先休息")
                    continue
                url = item["url"]
                if not book.available([item], now):
                    book.log(now, "deferred", site(url))
                    continue
                page = None
                try:
                    if image_url:
                        if not can_search_images or perceive is None:
                            book.log(now, "rejected", "本轮已查看过媒体")
                            continue
                        image_url, url, blocks, basis = await _pick_image(
                            items, decision, image_attempts, fetch, still_allowed)
                        # Only the selected image goes to vision. A failed inference
                        # ends this round's attempt but does not consume a daily view.
                        can_inspect = False
                        candidate = Page(url, f"图片 · {image_query}", "", original=url != image_url)
                        page = await asyncio.wait_for(observe_media(candidate, blocks, basis, perceive, still_allowed), 45)
                        if not still_allowed():
                            return
                        book.media_attempts += 1
                        book.log(now, "inspect", page.basis, page.url)
                    elif item.get("excerpt") and not video_id(url):
                        page = Page(url, item["title"], item["excerpt"], basis=item["basis"],
                                    original=item["basis"] == "订阅正文")
                    else:
                        page = await read_item(url, fetch)
                except Exception as error:
                    if image_url:
                        items = []
                    book.log(now, "read_failed", failure_code(error), url)
                    continue
                book.log(now, action, page.title, page.url, guided=bool(points))
                read_focus = True
                if points and action == "read" and not from_search:
                    book.inbox = [row for row in book.inbox if row != item]
                # A search that returned nothing, or a failed read, is not a
                # discovery to branch from. Only release the focus after reading.
                points = []
                if bid := video_id(page.url):
                    book.inbox = [r for r in book.inbox if video_id(r["url"]) != bid]
                items = book.available([{"url": url} for url in dict.fromkeys(page.authors + page.links)], now)
                image_query = ""
            elif action == "original" and page and page.original:
                page.original = False
                try:
                    page = await read_item(page.url, fetch)
                    items = book.available([{"url": url} for url in dict.fromkeys(page.authors + page.links)], now)
                    book.log(now, "original", page.title, page.url)
                except Exception as error:
                    book.log(now, "original_failed", failure_code(error), page.url)
            elif (action == "inspect" and page and can_inspect and perceive is not None
                  and 1 <= decision.item <= len(page.media)):
                can_inspect = False
                try:
                    viewed = await asyncio.wait_for(
                        inspect_media(page, page.media[decision.item - 1], fetch, perceive, rsshub, still_allowed), 45)
                    if not still_allowed():
                        return
                    book.media_attempts += 1
                    page = viewed
                    book.log(now, "inspect", page.basis, page.url)
                except Exception as error:
                    book.log(now, "media_failed", failure_code(error), page.url)
            elif action == "private" and 1 <= decision.item <= len(observation["notes"]):
                note = book.notes[-6:][decision.item - 1]
                note.share = False
                book.log(now, action, note.interest, note.url)
            elif action == "follow" and 1 <= decision.item <= len(follows) and len(book.sources) < max_sources:
                subscription = follows[decision.item - 1]
                interval = decision.minutes if "minutes" in decision.model_fields_set else subscription.minutes
                subscription.schedule(now, interval)
                if subscription.kind not in ("topic", "page"):
                    subscription.needs_baseline = True
                    after = book.poll_after.get(site(subscription.url), 0)
                    if after > now:
                        subscription.due = after
                    else:
                        book.defer_polls(subscription, now)
                        try:
                            await subscription.poll(fetch, now, search=search, rsshub=rsshub)
                        except Exception as error:
                            subscription.failed(now, error)
                            book.log(now, "feed_failed", subscription.error, subscription.label)
                book.sources.append(subscription)
                book.log(now, action, subscription.kind, subscription.label)
            elif action == "reschedule" and 1 <= decision.item <= len(book.sources):
                target = book.sources[decision.item - 1]
                target.schedule(now, decision.minutes)
                book.log(now, action, str(target.minutes), target.label)
            elif action == "unfollow" and 1 <= decision.item <= len(book.sources):
                old = book.sources.pop(decision.item - 1)
                book.inbox = [r for r in book.inbox if r["source"] != old.key]
                book.log(now, action, old.kind, old.label)
            elif (action == "save" and page and decision.interest and decision.reaction
                  and len(decision.detail) >= 4 and decision.detail in page.text):
                note = Note(at=now, url=page.url, title=page.title, detail=decision.detail, basis=page.basis,
                            interest=decision.interest, reaction=decision.reaction, share=decision.share,
                            taste=decision.taste, next_idea=decision.next_idea, angle=decision.angle)
                book.notes = [n for n in book.notes if n.identity != note.identity][-79:] + [note]
                book.log(now, action, note.interest, note.url)
            else:
                book.log(now, "rejected", action)

    def finish(state: Journal) -> None:
        if state.lease == token:
            state.lease, state.until = "", 0
            state.notes, state.history = book.notes, book.history
            state.inbox = book.inbox
            state.sources, state.sessions = book.sources, book.sessions
            state.poll_after, state.media_attempts = book.poll_after, book.media_attempts
            state.wake = min(book.wake, now + 3600) if book.available(book.inbox, now + 3600) else book.wake
            state.next_idea = book.next_idea
            if room_allowed is not None:
                if interest and tried:
                    retry = not read_focus and any(v.at == now and v.action in {"search", "image_search", "read_failed", "deferred", "rejected", "paused"} for v in book.history)
                    state.finish_interest(interest, now, follow_up=follow_up, after=book.wake, retry=retry)
                if any(i.after <= now and i != interest and room_allowed(i.room) for i in state.interests):
                    state.wake = min(state.wake, now + 1800)

    try:
        await asyncio.wait_for(run(), 150)
    except Exception as error:
        book.log(now, "paused", type(error).__name__)
        book.wake = max(book.wake, now + 3600)
    finally:
        await diary.edit(finish)
    return True
