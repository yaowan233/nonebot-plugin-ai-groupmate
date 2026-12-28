"""Public sources. Only observed links and queries can become subscriptions."""
import re
import json
import hashlib
from typing import Literal
from dataclasses import asdict, replace
from urllib.parse import urlsplit
from collections.abc import Callable, Awaitable

import httpx
from pydantic import Field, BaseModel

from .reading import LIMIT, Page, Entry, Fetch, Media, link, site, alternate, read_feed, read_page, plain_text
from .web_fetch import Download, DownloadHTTPError
from .file_workspace import FileTaskError

Search = Callable[[str], Awaitable[list[dict]]]
Kind = Literal["rss", "topic", "page", "bili_video", "bili_dynamic", "weibo", "github_release", "github_commit", "steam"]
NAMES = {"rss": "RSS / Atom", "topic": "话题", "page": "网页变化",
         "github_release": "GitHub 版本", "github_commit": "GitHub 提交", "steam": "Steam 公告",
         "bili_video": "B 站投稿", "bili_dynamic": "B 站动态", "weibo": "微博公开动态"}
BV = r"BV[A-Za-z0-9]{10}"
UID = r"[1-9][0-9]{0,18}"


def video_id(url: str) -> str:
    target = urlsplit(url)
    video = re.fullmatch(rf"/video/({BV})/?", target.path)
    if target.hostname in {"www.bilibili.com", "m.bilibili.com", "bilibili.com"} and video:
        return video[1]
    return ""


def video_url(bid: str) -> str:
    return f"https://www.bilibili.com/video/{bid}/"


def _native(entry: Entry, kind: Kind) -> tuple[Entry, set[str]]:
    """Match old GUID/link hashes too, then keep the native ID across providers."""
    target = urlsplit(entry.url)
    key = ""
    url = entry.url
    if kind == "bili_video" and (key := video_id(url)):
        url = video_url(key)
    elif kind == "bili_dynamic" and target.hostname == "t.bilibili.com" and re.fullmatch(r"/[1-9]\d{0,24}/?", target.path):
        key = target.path.strip("/")
        url = f"https://t.bilibili.com/{key}"
    if not key:
        return entry, {entry.identity}
    legacy = {entry.identity, digest(key), digest(url.rstrip("/")), digest(url.rstrip("/") + "/")}
    return replace(entry, identity=digest(key), url=url), legacy


class Unavailable(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def failure_code(error: Exception) -> str:
    if isinstance(error, DownloadHTTPError):
        return f"http_{error.status}"
    if isinstance(error, (Unavailable, FileTaskError)):
        return error.code
    return type(error).__name__


async def _bili(endpoint: str, fetch: Fetch) -> dict:
    doc = await fetch("https://api.bilibili.com/" + endpoint)
    if len(doc.data) > LIMIT or urlsplit(doc.url).hostname != "api.bilibili.com":
        raise Unavailable("bilibili_invalid")
    result = json.loads(doc.data)
    code = result.get("code")
    if code != 0:
        raise Unavailable(f"bilibili_{code}" if isinstance(code, int) else "bilibili_invalid")
    data = result.get("data")
    if not isinstance(data, dict) or data.get("is_risk"):
        raise Unavailable("bilibili_unavailable")
    return data


async def read_item(url: str, fetch: Fetch) -> Page:
    if bid := video_id(link(url)):
        data = await _bili(f"x/web-interface/view?bvid={bid}", fetch)
        if data.get("bvid") != bid or not data.get("title"):
            raise Unavailable("bilibili_video_invalid")
        owner = str((data.get("owner") or {}).get("mid", ""))
        links = [f"https://space.bilibili.com/{owner}"] if re.fullmatch(UID, owner) else []
        title = str(data["title"])[:160]
        text = title + "\n" + str(data.get("desc") or "")[:2200]
        page = Page(video_url(bid), title, text, links=links, basis="视频标题和简介")
        cid = data.get("cid")
        if type(cid) is int and 0 < cid < 10**20:
            page.media = [Media(kind, page.url, "第一分 P", cid, owner if links else "")
                          for kind in ("公开预览帧", "字幕")]
        return page
    return await read_page(url, fetch)


async def _uploads(uid: str, fetch: Fetch) -> list[Entry]:
    data = await _bili(f"x/space/arc/search?mid={uid}&pn=1&ps=10", fetch)
    videos = data["list"]["vlist"]
    entries = []
    for video in videos:
        bid = str(video.get("bvid", ""))
        if str(video.get("mid")) == uid and re.fullmatch(BV, bid):
            entries.append(Entry(digest(bid), str(video.get("title", ""))[:160],
                                 video_url(bid), str(video.get("created", ""))[:32]))
    if not entries and (videos or (data.get("page") or {}).get("count")):
        raise Unavailable("bilibili_invalid_list")
    return entries


async def _dynamics(uid: str, fetch: Fetch) -> list[Entry]:
    data = await _bili(f"x/polymer/web-dynamic/v1/feed/space?host_mid={uid}", fetch)
    entries = []
    for item in data["items"][:40]:
        modules = item.get("modules") or {}
        author = modules.get("module_author") or {}
        mid = str(item.get("id_str", ""))
        if str(author.get("mid")) != uid or not re.fullmatch(r"[1-9][0-9]{0,24}", mid):
            continue
        dynamic = modules.get("module_dynamic") or {}
        archive = (dynamic.get("major") or {}).get("archive") or {}
        if not (dynamic.get("desc") or {}).get("text") and re.fullmatch(BV, bid := str(archive.get("bvid", ""))):
            entries.append(Entry(digest(mid), str(archive.get("title", ""))[:100], video_url(bid)))
            continue
        text = str((dynamic.get("desc") or {}).get("text") or archive.get("title") or "").strip()[:1200]
        if text:
            entries.append(Entry(digest(mid), text[:100], f"https://t.bilibili.com/{mid}",
                                 str(author.get("pub_ts", ""))[:32], text, "B 站公开动态文字"))
    return entries


async def _weibo(uid: str, fetch: Fetch) -> list[Entry]:
    doc = await fetch(f"https://m.weibo.cn/api/container/getIndex?type=uid&value={uid}&containerid=107603{uid}")
    if len(doc.data) > LIMIT or urlsplit(doc.url).hostname != "m.weibo.cn":
        raise Unavailable("weibo_invalid")
    result = json.loads(doc.data)
    if result.get("ok") != 1:
        raise Unavailable("weibo_unavailable")
    entries = []
    for card in result["data"]["cards"][:40]:
        post = card.get("mblog") or {}
        mid = str(post.get("idstr") or post.get("id") or "")
        if str((post.get("user") or {}).get("id")) != uid or not re.fullmatch(r"[1-9][0-9]{0,24}", mid):
            continue
        text = plain_text(str(post.get("text") or ""))
        if text:
            entries.append(Entry(digest(mid), text[:100], f"https://m.weibo.cn/detail/{mid}",
                                 str(post.get("created_at", ""))[:64], text, "微博公开动态文字"))
    return entries


async def hub_download(origin: str, kind: Kind, uid: str, *, subtitles: bool = False) -> Download:
    """The operator fixes the origin in the environment. Never accept a route from a model or webpage."""
    routes = {"bili_video": "bilibili/user/video", "bili_dynamic": "bilibili/user/dynamic", "weibo": "weibo/user"}
    if not re.fullmatch(UID, uid):
        raise Unavailable("invalid_uid")
    route = f"{origin}/{routes[kind]}/{uid}" + ("?format=json" if subtitles else "")
    public = "https://weibo.com/" if kind == "weibo" else "https://www.bilibili.com/"

    async with httpx.AsyncClient(trust_env=False, timeout=12, follow_redirects=False) as client:
        async with client.stream("GET", route, headers={"Accept-Encoding": "identity"}) as response:
            if response.status_code != 200:
                raise Unavailable(f"rsshub_http_{response.status_code}")
            if response.headers.get("content-encoding", "identity").lower() not in {"", "identity"}:
                raise Unavailable("rsshub_encoding")
            data = bytearray()
            async for chunk in response.aiter_bytes(65536):
                if len(data) + len(chunk) > LIMIT:
                    raise Unavailable("rsshub_size")
                data.extend(chunk)
    return Download(bytes(data), public, "feed.xml", "application/xml")


async def _rsshub(origin: str, kind: Kind, uid: str) -> list[Entry]:
    feed = await hub_download(origin, kind, uid)

    async def download(_: str) -> Download:
        return feed

    entries = await read_feed(feed.url, download)
    domains = {"weibo.com", "www.weibo.com", "m.weibo.cn"} if kind == "weibo" else {
        "www.bilibili.com", "t.bilibili.com", "m.bilibili.com", "bilibili.com"}
    valid = [e for e in entries if urlsplit(e.url).hostname in domains]
    if entries and not valid:
        raise Unavailable("rsshub_unexpected_links")
    return valid


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:32]


def snapshot(page: Page) -> str:
    if not page.text.strip():
        raise ValueError("empty page")
    return digest(page.title + "\n" + page.text)


def results(rows: list[dict]) -> list[dict]:
    clean: dict[str, dict] = {}
    for row in rows[:24]:
        if isinstance(row.get("url"), str) and (url := link(row["url"])):
            if bid := video_id(url):
                url = video_url(bid)
            clean[url] = {"url": url, "title": str(row.get("title") or "")[:130],
                          "summary": str(row.get("content") or "")[:300]}
    return alternate(clean.values(), lambda r: site(r["url"]))[:6]


class Source(BaseModel):
    # Old diaries contain only url/due/seen/failures for ordinary feeds.
    kind: Kind = "rss"
    url: str = ""
    query: str = ""
    due: int = 0
    minutes: int = 120
    seen: list[str] = Field(default_factory=list)
    failures: int = 0
    error: str = ""
    needs_baseline: bool = False

    @property
    def key(self) -> str:
        kind = "rss" if self.kind in ("github_release", "github_commit", "steam") else self.kind
        return digest(kind + "\n" + (self.query.casefold() or self.url))

    @property
    def label(self) -> str:
        return self.query or self.url

    def describe(self) -> dict:
        return {"kind": self.kind, "target": self.label, "minutes": self.minutes,
                "due": self.due, "failures": self.failures, "error": self.error}

    def schedule(self, now: int, minutes: int) -> None:
        self.minutes = max(360 if self.kind == "topic" else 30, minutes)
        self.due = now + self.minutes * 60

    def failed(self, now: int, error: Exception) -> None:
        self.failures = min(6, self.failures + 1)
        self.due = now + min(7 * 86400, max(self.minutes * 60, 1800) * 2**self.failures)
        self.error = failure_code(error)

    async def poll(self, fetch: Fetch, now: int, *, search: Search, rsshub: str = "") -> list[dict]:
        if self.kind == "topic":
            entries = [Entry(digest(r["url"]), r["title"], r["url"]) for r in results(await search(self.query))]
        elif self.kind == "page":
            page = await read_page(self.url, fetch)
            entries = [Entry(snapshot(page), page.title, page.url, excerpt=page.text, basis=page.basis)]
        elif self.kind in ("bili_video", "bili_dynamic", "weibo"):
            uid = urlsplit(self.url).path.rstrip("/").rsplit("/", 1)[-1]
            if not re.fullmatch(UID, uid):
                raise Unavailable("invalid_uid")
            reader = {"bili_video": _uploads, "bili_dynamic": _dynamics, "weibo": _weibo}
            entries = await _rsshub(rsshub, self.kind, uid) if rsshub else await reader[self.kind](uid, fetch)
        else:
            entries = await read_feed(self.url, fetch)
        known = set(self.seen)
        ids = []
        fresh = []
        for entry in entries:
            item, aliases = _native(entry, self.kind)
            if not self.needs_baseline and known.isdisjoint(aliases):
                fresh.append(asdict(item))
            ids.append(item.identity)
            known.add(item.identity)
        self.needs_baseline = False
        self.seen = list(dict.fromkeys(ids + self.seen))[:256]
        self.schedule(now, self.minutes)
        self.failures, self.error = 0, ""
        return fresh


def options(page: Page | None, items: list[dict], topic: Source | None, sources: list[Source]) -> list[Source]:
    candidates = [Source(url=url) for url in page.feeds] if page else []
    for url in ([page.url, *page.authors, *page.links] if page else []) + [i["url"] for i in items]:
        safe = link(url)
        if not safe:
            continue
        target = urlsplit(safe)
        if target.hostname == "github.com" and (
                repo := re.match(r"^/([a-zA-Z0-9_-]+)/([a-zA-Z0-9_.-]+)(?:/|$)", target.path)):
            name = repo[2].removesuffix(".git")
            if name.strip("."):
                root = f"https://github.com/{repo[1]}/{name}"
                candidates.extend([Source(kind="github_release", url=f"{root}/releases.atom"),
                                   Source(kind="github_commit", url=f"{root}/commits.atom")])
        if target.hostname in {"store.steampowered.com", "steamcommunity.com"} and (
                app := re.match(r"^/(?:news/)?app/([1-9][0-9]{0,9})(?:/|$)", target.path)):
            candidates.append(Source(kind="steam", url=f"https://store.steampowered.com/feeds/news/app/{app[1]}/"))
        if re.search(r"(?:\.(?:rss|atom|xml)|/(?:feed|rss|atom))/?$", target.path, re.I):
            candidates.append(Source(url=safe))
        if target.hostname == "space.bilibili.com" and (match := re.match(rf"^/({UID})(?:/|$)", target.path)):
            space = f"https://space.bilibili.com/{match[1]}"
            candidates.extend([Source(kind="bili_video", url=space), Source(kind="bili_dynamic", url=space)])
        if target.hostname in {"weibo.com", "www.weibo.com", "m.weibo.cn"} and (
                match := re.match(rf"^/(?:(?:u|profile)/)?({UID})(?:/|$)", target.path)):
            candidates.append(Source(kind="weibo", url=f"https://weibo.com/u/{match[1]}"))
        if page and safe in page.authors:
            candidates.append(Source(kind="page", url=safe, minutes=360, needs_baseline=True))
    if page and page.text and page.basis == "网页正文":
        candidates.append(Source(kind="page", url=page.url, seen=[snapshot(page)], minutes=360))
    existing = {s.key for s in sources}
    choices: dict[str, Source] = {}
    for candidate in candidates:
        if candidate.key not in existing:
            choices.setdefault(candidate.key, candidate)
    return list(choices.values())[:12] + ([topic] if topic and topic.key not in existing else [])
