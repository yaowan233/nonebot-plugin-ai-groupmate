"""Read-only public reading. All network traffic uses the pinned public downloader."""
import re
import asyncio
import hashlib
import ipaddress
from typing import TypeVar
from dataclasses import field, dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit, parse_qsl, urlencode
from collections.abc import Callable, Iterable, Awaitable

from defusedxml import ElementTree

from .web_fetch import Download, public_url
from .file_workspace import FileTaskError

Fetch = Callable[[str], Awaitable[Download]]
LIMIT = 1_500_000
T = TypeVar("T")


def site(url: str) -> str:
    """Approximate a publisher for rotation only. Never use this as an access check."""
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    parts = host.split(".")
    n = 3 if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in {"co", "org", "com", "net", "gov", "edu"} else 2
    root = ".".join(parts[-n:])
    return {"b23.tv": "bilibili.com", "weibo.cn": "weibo.com", "youtu.be": "youtube.com",
            "steamcommunity.com": "steampowered.com"}.get(root, root)


def alternate(rows: Iterable[T], key: Callable[[T], str]) -> list[T]:
    """Stable round robin, preserving order inside each site."""
    counts: dict[str, int] = {}

    def rank(row: T) -> int:
        name = key(row)
        counts[name] = counts.get(name, 0) + 1
        return counts[name]

    return sorted(rows, key=rank)


def link(raw: str, base: str = "") -> str:
    """Keep usable, public, non-credentialed links only. DNS is checked again on fetch."""
    try:
        value = public_url(urljoin(base, raw.strip()))
        if len(str(value)) > 768 or re.search(r"@|\[CQ:", str(value), re.I):
            return ""
        host = value.host.rstrip(".")
        if "." not in host or host.endswith((".local", ".internal", ".localhost")):
            return ""
        try:
            if not ipaddress.ip_address(host).is_global:
                return ""
        except ValueError:
            pass
        parts = urlsplit(str(value))
        args = []
        for k, v in parse_qsl(parts.query, max_num_fields=16):
            if re.search("token|auth|pass|session|key|code|sign|ticket|secret|cookie|credential|redirect", k, re.I):
                return ""
            if not k.lower().startswith(("utm_", "fbclid", "gclid")):
                args.append((k, v))
        return parts._replace(query=urlencode(args)).geturl()
    except (ValueError, FileTaskError):
        return ""


@dataclass(frozen=True)
class Media:
    kind: str
    url: str
    label: str = ""
    cid: int = 0
    uid: str = ""


@dataclass
class Page:
    url: str
    title: str
    text: str
    feeds: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    basis: str = "网页正文"
    media: list[Media] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)
    original: bool = False


class _HTML(HTMLParser):
    def __init__(self, url: str):
        super().__init__()
        self.page = Page(url, "", "")
        self.chunks: list[str] = []
        self.hidden = 0
        self.title = False
        self.player = ""

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "template", "noscript", "svg"):
            self.hidden += 1
        if self.hidden:
            return
        if tag == "title":
            self.title = True
        fields = dict(attrs)
        if tag in ("audio", "video"):
            self.player = tag
        if tag in ("audio", "video", "source", "track", "img"):
            src = fields.get("src")
            if not src or not (url := link(src, self.page.url)):
                return
            if tag == "track" and fields.get("kind", "subtitles") in ("subtitles", "captions"):
                self._attach(Media("字幕", url, (fields.get("label") or fields.get("srclang") or "")[:60]))
            elif tag == "img":
                alt = (fields.get("alt") or "").strip()
                if alt and not any(re.fullmatch(r"[0-9]{1,5}", n) and int(n) < 80
                                   for n in (fields.get("height") or "", fields.get("width") or "")):
                    self._attach(Media("图片", url, alt[:60]))
            elif self.player and tag in ("source", "video", "audio"):
                if self.player == "video":
                    self._attach(Media("视频抽帧", url))
                self._attach(Media("语音片段", url))
            return
        if tag not in ("a", "link"):
            return
        href = fields.get("href")
        if not href:
            return
        if "author" in (fields.get("rel") or "").lower().split() and len(self.page.authors) < 3:
            url = link(href, self.page.url)
            if url and url != self.page.url and url not in self.page.authors:
                self.page.authors.append(url)
        if tag == "link" and not (
            "alternate" in (fields.get("rel") or "").lower().split()
            and (fields.get("type") or "").lower().split(";")[0] in {"application/rss+xml", "application/atom+xml"}
        ):
            return
        items = self.page.links if tag == "a" else self.page.feeds
        if len(items) < (10 if tag == "a" else 6):
            url = link(href, self.page.url)
            if url and url != self.page.url and url not in items:
                items.append(url)

    def _attach(self, media: Media) -> None:
        if media not in self.page.media and sum(m.kind == media.kind for m in self.page.media) < 3:
            self.page.media.append(media)

    def handle_endtag(self, tag):
        if tag == self.player:
            self.player = ""
        if tag in ("script", "style", "template", "noscript", "svg"):
            self.hidden = max(0, self.hidden - 1)
        if tag == "title":
            self.title = False

    def handle_data(self, data):
        if self.hidden:
            return
        if self.title:
            self.page.title = (self.page.title + data.strip())[:160]
        else:
            self.chunks.append(data)


def plain_text(html: str) -> str:
    parser = _HTML("")
    parser.feed(html[:12000])
    parser.close()
    return " ".join(" ".join(parser.chunks).split())[:1200]


async def read_page(url: str, fetch: Fetch) -> Page:
    safe = link(url)
    if not safe:
        raise ValueError("invalid public URL")
    return await asyncio.to_thread(_parse_page, await fetch(safe))


def _parse_page(doc: Download) -> Page:
    base = link(doc.url)
    if not base or len(doc.data) > LIMIT:
        raise ValueError("unusable page")
    mime = doc.content_type.lower().split(";")[0]
    text = doc.data.decode("utf-8", errors="replace")
    if mime == "text/plain":
        return Page(base, "", " ".join(text.split())[:3600])
    if mime not in ("text/html", "application/xhtml+xml"):
        raise ValueError("not a text page")
    html = _HTML(base)
    html.feed(text)
    html.close()
    html.page.title = " ".join(html.page.title.split())
    html.page.text = " ".join(" ".join(html.chunks).split())[:3600]
    return html.page


@dataclass(frozen=True)
class Entry:
    identity: str
    title: str
    url: str
    published: str = ""
    excerpt: str = ""
    basis: str = "订阅正文"


async def read_feed(url: str, fetch: Fetch) -> list[Entry]:
    safe = link(url)
    if not safe:
        raise ValueError("invalid feed URL")
    return await asyncio.to_thread(_parse_feed, await fetch(safe))


def _parse_feed(doc: Download) -> list[Entry]:
    if len(doc.data) > LIMIT or not link(doc.url):
        raise ValueError("unusable feed")
    root = ElementTree.fromstring(doc.data, forbid_dtd=True)
    for elem in root.iter():
        elem.tag = elem.tag.rsplit("}", 1)[-1]
    if root.tag not in {"feed", "rss", "RDF"}:
        raise ValueError("not RSS/Atom")
    entries: dict[str, Entry] = {}
    for item in root.iter():
        if item.tag not in ("item", "entry"):
            continue
        raw = next((el.get("href") or el.text for el in item.findall("link")
                    if el.get("rel", "alternate") == "alternate"), "")
        href = link(raw, doc.url) if raw else ""
        if not href:
            continue
        guid = (item.findtext("guid") or item.findtext("id") or href).strip() or href
        identity = hashlib.sha256(guid.encode()).hexdigest()[:32]
        date = item.findtext("published") or item.findtext("pubDate") or item.findtext("updated") or ""
        title = " ".join((item.findtext("title") or "").split())[:160]
        body = next((item.find(name) for name in ("encoded", "content", "description", "summary")
                     if item.find(name) is not None), None)
        excerpt = plain_text(" ".join(body.itertext())) if body is not None else ""
        entries[identity] = Entry(identity, title, href, date[:64], excerpt)
        if len(entries) >= 40:
            break
    return list(entries.values())
