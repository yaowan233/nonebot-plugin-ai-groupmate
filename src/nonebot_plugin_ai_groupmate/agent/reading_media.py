"""Bounded evidence from a page the reader already chose. Never hand a URL to a model or decoder."""
import re
import json
import wave
import base64
import shutil
import asyncio
import subprocess
from io import BytesIO
from dataclasses import replace
from urllib.parse import unquote, urlsplit
from collections.abc import Callable, Awaitable

from PIL import Image

from .reading import LIMIT, Page, Fetch, Media, link
from .web_fetch import Download
from .subscriptions import Unavailable, _bili, video_id, hub_download

Perceive = Callable[[list[dict]], Awaitable[str]]
TIMESTAMP = r"(?:\d{1,3}:)?\d{2}:\d{2}[.,]\d{3}"
CUE = re.compile(rf"^({TIMESTAMP})[ \t]+-->[ \t]+({TIMESTAMP})[^\n]*\n(.+)", re.S)


def _seconds(value: str) -> float:
    seconds = 0.0
    for part in value.replace(",", ".").split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def _excerpt(cues: list[tuple[float, float, str]]) -> tuple[str, str]:
    lines = []
    start, end = -1.0, 0.0
    for begin, finish, text in cues:
        text = " ".join(re.sub(r"<[^>\n]{1,200}>", "", text).split())[:260]
        if not text or not (0 <= begin < finish <= 86400 and begin <= (start if start >= 0 else begin) + 45):
            continue
        if start < 0:
            start = begin
        if begin < start or finish > start + 45:
            continue
        lines.append(f"[{begin:g}s] {text}")
        end = max(end, finish)
        if len(lines) >= 16:
            break
    if not lines:
        raise Unavailable("no_captions")
    return "\n".join(lines), f"字幕 {start:g}–{end:g} 秒，未核实画面或声音"


def _subtitles(raw: str) -> tuple[str, str]:
    cues = []
    for block in re.split(r"\n[ \t]*\n", raw[:160000].replace("\r", "").strip())[:80]:
        match = CUE.match(block) or CUE.match(block.partition("\n")[2])
        if match:
            cues.append((_seconds(match[1]), _seconds(match[2]), match[3]))
    return _excerpt(cues)


def _asset(raw: str) -> str:
    url = link(raw, "https://www.bilibili.com/")
    target = urlsplit(url)
    if target.scheme != "https" or not (target.hostname or "").endswith((".hdslb.com", ".bilibili.com", ".bilivideo.com")):
        raise Unavailable("unexpected_media_host")
    return url


async def _captions(media: Media, fetch: Fetch, hub: str) -> tuple[str, str]:
    if not media.cid:
        doc = await fetch(media.url)
        if len(doc.data) > LIMIT or not link(doc.url):
            raise Unavailable("invalid_captions")
        return _subtitles(doc.data.decode("utf-8-sig", "replace"))
    bid = video_id(media.url)
    if hub and media.uid:
        feed = await hub_download(hub, "bili_video", media.uid, subtitles=True)
        for item in json.loads(feed.data)["items"][:40]:
            if video_id(link(item.get("url", ""))) != bid:
                continue
            for att in item.get("attachments", [])[:12]:
                prefix = "data:text/plain;charset=utf-8,"
                raw = att.get("url", "")
                if att.get("mime_type") == "text/srt" and raw.startswith(prefix):
                    return _subtitles(unquote(raw[len(prefix):]))
        raise Unavailable("no_captions")
    data = await _bili(f"x/player/wbi/v2?bvid={bid}&cid={media.cid}", fetch)
    if data.get("bvid") != bid or data.get("cid") != media.cid:
        raise Unavailable("video_mismatch")
    tracks = (data.get("subtitle") or {}).get("subtitles") or []
    if not tracks:
        raise Unavailable("no_captions")
    doc = await fetch(_asset(tracks[0]["subtitle_url"]))
    if len(doc.data) > LIMIT or not _asset(doc.url):
        raise Unavailable("invalid_captions")
    return _excerpt([(float(cue["from"]), float(cue["to"]), str(cue["content"]))
                     for cue in json.loads(doc.data)["body"][:80]])


def _image(im: Image.Image) -> dict:
    im.thumbnail((640, 480))
    buf = BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=84)
    jpeg = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg}}


def _images(doc: Download, sheet: dict | None = None, *, label: str = "网页配图") -> tuple[list[dict], str]:
    with Image.open(BytesIO(doc.data), formats=("JPEG", "PNG", "WEBP", "GIF")) as im:
        if im.width * im.height > 20_000_000:
            raise Unavailable("image_too_large")
        if not sheet:
            return [_image(im)], f"{label}，第一帧"
        cols, rows, w, h = (sheet[k] for k in ("img_x_len", "img_y_len", "img_x_size", "img_y_size"))
        if (not all(type(n) is int and 0 < n <= 4096 for n in (cols, rows, w, h))
                or im.size != (cols * w, rows * h) or cols * rows > 400):
            raise Unavailable("invalid_sheet")
        times = sheet["index"]
        if times[:2] == [0, 0]:
            times = times[1:]
        times = times[:cols * rows]
        if not times or any(type(t) is not int or not 0 <= t <= 86400 for t in times) or times != sorted(times):
            raise Unavailable("missing_preview_times")
        indexes = sorted({round(i * (len(times) - 1) / 3) for i in range(4)})
        frames = []
        for i in indexes:
            x, y = (i % cols) * w, (i // cols) * h
            frames.append(_image(im.crop((x, y, x + w, y + h))))
        label = "、".join(str(times[i]) for i in indexes)
        return frames, f"第一分 P 公开预览帧，约 {label} 秒，未播放视频或音频"


async def _preview(media: Media, fetch: Fetch) -> tuple[list[dict], str]:
    bid = video_id(media.url)
    sheet = await _bili(f"x/player/videoshot?bvid={bid}&cid={media.cid}&index=1", fetch)
    if not sheet.get("image"):
        raise Unavailable("no_preview")
    doc = await fetch(_asset(sheet["image"][0]))
    _asset(doc.url)
    return await asyncio.to_thread(_images, doc, sheet)


def _clip(doc: Download, speech: bool) -> tuple[list[dict], str]:
    binary = shutil.which("ffmpeg")
    if not binary:
        raise Unavailable("ffmpeg_unavailable")
    # Only demux bytes already fetched under the public download cap. No URL, filename or playlist input.
    args = [binary, "-nostdin", "-hide_banner", "-v", "error", "-max_alloc", "67108864",
            "-protocol_whitelist", "pipe", "-format_whitelist", "mov,matroska,webm,ogg,wav,mp3,flac,aac,mpeg",
            "-threads", "1", "-filter_threads", "1", "-i", "pipe:0", "-t", "16"]
    if speech:
        args.extend(["-vn", "-ac", "1", "-ar", "16000", "-f", "s16le"])
    else:
        args.extend(["-an", "-vf", "fps=1/4:round=up,scale=480:270:force_original_aspect_ratio=decrease,pad=480:270:(ow-iw)/2:(oh-ih)/2",
                     "-frames:v", "4", "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo"])
    raw = subprocess.run([*args, "pipe:1"], input=doc.data, timeout=10, check=True, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    if speech and 16000 <= len(raw) <= 16 * 32000 and any(raw):
        buf = BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(raw)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return [{"type": "input_audio", "input_audio": {"data": encoded, "format": "wav"}}], f"开头 {len(raw)/32000:.1f} 秒语音识别，可能有误"
    size = 480 * 270 * 3
    if not speech and 0 < len(raw) <= 4 * size and not len(raw) % size:
        frames = [_image(Image.frombytes("RGB", (480, 270), raw[i:i+size])) for i in range(0, len(raw), size)]
        return frames, f"视频前段抽帧 {len(frames)} 张，约每 4 秒一帧，未听声音"
    raise Unavailable("clip_unavailable")


async def image_preview(url: str, fetch: Fetch, label: str) -> tuple[list[dict], str]:
    doc = await fetch(url)
    if not link(doc.url):
        raise Unavailable("invalid_media")
    return await asyncio.to_thread(_images, doc, label=label)


async def observe_media(page: Page, blocks: list[dict], basis: str, perceive: Perceive,
                        allowed: Callable[[], bool]) -> Page:
    if not allowed():
        raise Unavailable("disabled")
    text = (await perceive(blocks)).strip()[:800]
    if len(text) < 4 or text.startswith("UNKNOWN"):
        raise Unavailable("no_observation")
    return replace(page, text=text, basis=basis + "，模型辨识", media=[])


async def inspect_media(page: Page, media: Media, fetch: Fetch, perceive: Perceive,
                        hub: str = "", allowed: Callable[[], bool] = lambda: True) -> Page:
    if media not in page.media or not allowed():
        raise Unavailable("unknown_media")
    if media.kind == "字幕":
        text, basis = await _captions(media, fetch, hub)
        if media.cid:
            basis = "第一分 P " + basis
        return replace(page, text=text, basis=basis, media=[])
    if media.cid:
        blocks, basis = await _preview(media, fetch)
    elif media.kind in ("图片", "检索图片"):
        label = "检索图片" if media.kind == "检索图片" else "网页配图"
        blocks, basis = await image_preview(media.url, fetch, label)
    else:
        doc = await fetch(media.url)
        if not link(doc.url):
            raise Unavailable("invalid_media")
        blocks, basis = await asyncio.to_thread(_clip, doc, media.kind == "语音片段")
    return await observe_media(page, blocks, basis, perceive, allowed)
