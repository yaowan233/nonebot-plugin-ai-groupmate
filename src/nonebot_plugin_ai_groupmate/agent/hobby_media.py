"""Render the author's chosen edition only. No file lookup by model-provided path."""

from __future__ import annotations

import io
import re
import html
import json
import math
import wave
import asyncio
import tempfile
from typing import Literal
from pathlib import Path
from dataclasses import dataclass

from nonebot import logger
from sqlalchemy import select
from nonebot_plugin_orm import get_session
from nonebot_plugin_alconna import UniMessage

from ..model import Initiative, ChatHistory
from .delivery import OutboundIdentity, send_and_finalize
from .file_content import create_document
from .task_privacy import TaskAudience
from .file_delivery import file_message
from ..participation import group_delivery_allowed
from .file_workspace import clean_filename
from ..runtime_config import get_runtime_config
from ..scheduled_tasks import utcnow
from ..message_metadata import is_reliable_platform_id


@dataclass(frozen=True)
class Display:
    kind: Literal["voice", "file", "image"]
    name: str
    mime: str
    data: bytes


def score(body: str) -> list[list[int]]:
    notes = json.loads(body)
    if not isinstance(notes, list) or not 1 <= len(notes) <= 128:
        raise ValueError("invalid note count")
    for note in notes:
        if not isinstance(note, list) or len(note) != 3 or not all(type(x) is int for x in note):
            raise ValueError("invalid note")
        start, hz, duration = note
        if not (start >= 0 and 40 <= hz <= 4000 and 20 <= duration <= 5000 and start + duration <= 20_000):
            raise ValueError("out of range")
    return notes


def _sound(body: str) -> bytes:
    import numpy as np

    notes = score(body)
    rate = 24000
    ms = rate // 1000
    samples = np.zeros(ms * max(t + length for t, _, length in notes), dtype=float)
    for t, hz, length in notes:
        indices = np.arange(length * ms)
        ramp = np.minimum(np.minimum(indices, indices[::-1]) / (5 * ms), 1)
        samples[t * ms:(t + length) * ms] += np.sin(indices * (2 * math.pi * hz / rate)) * ramp
    samples *= 8000 / max(1.0, float(np.max(np.abs(samples))))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


def _page(body: str) -> bytes:
    """Rebuild an offline document from native HTML controls. Never ship generated script."""
    from bs4 import BeautifulSoup
    from bs4.element import Tag, NavigableString

    allowed = set(("html head title body main header footer article section div p span h1 h2 h3 h4 ul ol li "
                   "strong b em i small code pre table thead tbody tr th td blockquote br hr "
                   "details summary label input select option progress meter").split())
    soup = BeautifulSoup(body, "html.parser")
    if soup.find("script"):
        raise ValueError("scripts not supported")
    out = ['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
           """<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'">""",
           "<style>body{max-width:42em;margin:4vh auto;padding:1em;font:18px/1.7 sans-serif}summary,label{cursor:pointer}"
           "details{margin:1em 0}summary{color:#12625a}label:has(:checked){background:#cdf1e2}pre{white-space:pre-wrap}</style>"]

    def append(node, depth: int) -> None:
        if isinstance(node, NavigableString):
            if type(node) is NavigableString:
                out.append(html.escape(str(node)))
            return
        if not isinstance(node, Tag) or depth > 24 or node.name not in allowed:
            raise ValueError("unsupported page element")
        attrs = []
        for k, v in node.attrs.items():
            if k not in {"type", "open", "name", "min", "max", "step", "value", "checked", "selected", "for", "id", "lang"}:
                raise ValueError("unsupported page attribute")
            attrs.append(f' {k}="{html.escape(str(v), quote=True)}"')
        if node.name in {"html", "body"}:
            for child in node.children:
                append(child, depth + 1)
            return
        if node.name == "head":
            return
        if node.name == "input" and node.get("type") not in ("checkbox", "radio", "range"):
            raise ValueError("unsupported control")
        out.append(f"<{node.name}{''.join(attrs)}>")
        for child in node.children:
            append(child, depth + 1)
        if node.name not in {"br", "hr", "input"}:
            out.append(f"</{node.name}>")

    for child in soup.children:
        append(child, 0)
    return "".join(out).encode("utf-8")


def _drawing(body: str) -> str:
    from xml.etree.ElementTree import tostring

    from defusedxml.ElementTree import fromstring

    root = fromstring(body, forbid_dtd=True)
    if root.tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("expected SVG")
    # Keep references local. Reject filters, scripting, embedded images and stylesheets.
    allowed = {"svg", "g", "defs", "title", "desc", "circle", "ellipse", "line", "polyline", "polygon",
               "rect", "path", "text", "tspan", "use", "linearGradient", "radialGradient", "stop", "clipPath"}
    ids = {n.attrib["id"]: n for n in root.iter() if "id" in n.attrib}
    pending = [(root, 0)]
    budget = 512
    while pending:
        node, depth = pending.pop()
        budget -= 1
        if budget < 0 or depth > 20:
            raise ValueError("drawing too complex")
        tag = node.tag.removeprefix("{http://www.w3.org/2000/svg}")
        if tag not in allowed or (tag == "svg" and node is not root):
            raise ValueError("unsupported drawing element")
        pending.extend((child, depth + 1) for child in node)
        for key, value in node.attrib.items():
            key = key.split("}")[-1].lower()
            if (key.startswith("on") or key in {"style", "base"} or (key == "href" and not value.startswith("#"))
                    or ("url" in value.lower() and not re.fullmatch(r"url\(#[\w-]+\)", value))):
                raise ValueError("unsupported drawing attribute")
            if key == "href" or value.startswith("url(#"):
                target = ids.get(value[1:] if key == "href" else value[5:-1])
                if target is None:
                    raise ValueError("unknown drawing reference")
                pending.append((target, depth + 1))
    x, y, w, h = map(float, root.get("viewBox", "").replace(",", " ").split())
    if not (math.isfinite(x) and math.isfinite(y) and .001 <= w <= 100_000 and .001 <= h <= 100_000 and .05 <= w / h <= 20):
        raise ValueError("invalid viewBox")
    scale = 1200 / max(w, h)
    root.set("width", str(round(w * scale)))
    root.set("height", str(round(h * scale)))
    return tostring(root, encoding="unicode")


def validate_exhibit(edition: dict) -> None:
    """Reject unsupported media before putting the edition into any room's queue."""
    fmt, body = edition["format"], edition["body"]
    if fmt == "svg":
        _drawing(body)
    elif fmt == "html":
        _page(body)
    elif fmt == "sound":
        score(body)


def render(title: str, edition: dict) -> Display:
    from .hobbies import CONTENT_TYPES

    stem = clean_filename(title)[:40] + f" v{edition['number']}"
    body, fmt = edition["body"], edition["format"]
    if fmt == "sound":
        return Display("voice", stem + ".wav", "audio/wav", _sound(body))
    if fmt == "svg":
        import resvg_py

        return Display("image", stem + ".png", "image/png", resvg_py.svg_to_bytes(svg_string=_drawing(body)))
    if fmt == "html":
        return Display("file", stem + ".html", "text/html", _page(body))
    if fmt in {"txt", "md", "csv", "tsv", "json"}:
        name = stem + "." + fmt
        return Display("file", name, CONTENT_TYPES[fmt], create_document(name, body))
    raise ValueError("unsupported work")


async def prepare_display(key: tuple[str, str], title: str, revision: str) -> Display | None:
    """Resolve by scoped revision before claiming. The transport still has to win the claim."""
    from .public_discovery import pending_display

    config = get_runtime_config()
    if not config.agent_file_tools_enabled:
        return None
    if title:
        async with get_session() as db:
            project = await db.scalar(select(Initiative.project).where(
                Initiative.bot_id == key[0], Initiative.session_id == key[1], Initiative.title == title,
                Initiative.revision == revision, Initiative.share.is_not(None), Initiative.expires_at > utcnow(),
            ))
        if not project or project.get("progress_only") or not project.get("editions"):
            return None
        edition = project["editions"][-1]
        if project.get("display") != edition["number"] or project.get("offered") != edition["number"]:
            return None
    else:
        public = await pending_display(key[0], revision)
        if not public:
            return None
        title, edition = public
    if await TaskAudience(*key, False).check(title + "\n" + edition["body"], key[1], False):
        return None
    try:
        display = await asyncio.to_thread(render, title, edition)
        if display.kind == "image":
            from .drawing_safety import review_result, session_reviewer
            from .image_generation import GeneratedImage

            primary = session_reviewer(config, session_id=key[1], user_id="__group__")
            await review_result(config, GeneratedImage(display.data, {}), primary=primary)
        return display
    except Exception as error:
        logger.warning(f"[作品展示] 未准备好 type={type(error).__name__}")
        return None


async def send_part(db, session_id: str, bot_name: str, display: Display, *, options: dict,
                    recovery: bool, identity: OutboundIdentity | None) -> str:
    """Voice and file segments need their own receipt. Never retry an ambiguous send."""
    if not group_delivery_allowed(session_id) or not get_runtime_config().agent_file_tools_enabled:
        return ""

    def record(message_id: str):
        return [ChatHistory(session_id=session_id, user_id=bot_name, user_name=bot_name, content_type="bot",
                            content=f"id: {message_id}\n[作品] {display.name}")]

    with tempfile.TemporaryDirectory(prefix="groupmate-work-") as tmp:
        if display.kind == "voice":
            message = UniMessage.voice(raw=display.data, mimetype=display.mime, name=display.name)
        elif display.kind == "file":
            path = Path(tmp) / display.name
            path.write_bytes(display.data)
            message = file_message(path, display.name)
        else:
            raise ValueError("images travel with the caption")
        receipt = await send_and_finalize(db, session_id, message, send_options={**options, "fallback": False},
                                          record=record, recovery_enabled=recovery, outbound_identity=identity)
    return receipt.message_id if is_reliable_platform_id(receipt.message_id) else ""
