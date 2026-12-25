"""Bounded, private observations of the actual deliverable. No generation or external fetches."""

import io
import json
import wave
import base64
import asyncio
from typing import Any
from dataclasses import dataclass

from nonebot import logger

from .hobby_media import render


@dataclass(frozen=True)
class Preview:
    facts: dict
    attachment: dict | None = None

    def measurements(self) -> dict:
        # Store measurements only. Never copy the preview or file into the next edition.
        return {k: v for k, v in self.facts.items() if k not in {"交付正文", "离线正文", "限制"}}

    def message(self, context: dict) -> str | list[str | dict]:
        body = json.dumps({**context, "成品实查": self.facts}, ensure_ascii=False)
        if self.attachment:
            return [{"type": "text", "text": body}, self.attachment]
        return body


def _audio(data: bytes, allow_audio: bool) -> Preview:
    import numpy as np

    with wave.open(io.BytesIO(data)) as stream:
        rate, channels, frames = stream.getframerate(), stream.getnchannels(), stream.getnframes()
        if (
            channels not in (1, 2)
            or stream.getsampwidth() != 2
            or not 8000 <= rate <= 96000
            or not 0 < frames <= rate * 31
        ):
            raise ValueError("unexpected Sound format")
        samples = np.frombuffer(stream.readframes(frames), dtype="<i2").reshape(frames, channels)
    levels = samples.astype(np.float32) / 32768
    peak = float(np.abs(levels).max())
    if peak <= 16 / 32768:
        raise ValueError("silent")
    power = (levels**2).mean(axis=1)
    envelope = [
        round(10 * float(np.log10(max(1e-9, float(chunk.mean())))), 1)
        for chunk in np.array_split(power, min(10, frames))
    ]
    facts = {
        "时长秒": round(frames / rate, 2),
        "声道": channels,
        "峰值占满幅": round(peak, 3),
        "从头到尾等分各段均方根电平dBFS": envelope,
    }
    if allow_audio:
        return Preview(
            facts,
            {
                "type": "input_audio",
                "input_audio": {
                    "format": "wav",
                    "data": base64.b64encode(data).decode("ascii"),
                },
            },
        )
    return Preview({**facts, "限制": "只有实测电平和时长，未听音，不能断言音色、旋律或听感。"})


def _inspect(title: str, edition: dict, audio: bytes, images: bool, hear: bool) -> Preview:
    fmt = edition["format"]
    if fmt == "sound":
        return _audio(audio, hear)
    display = render(title, edition)
    facts: dict[str, Any] = {"格式": fmt, "文件字节": len(display.data)}
    if fmt == "svg":
        from PIL import Image

        with Image.open(io.BytesIO(display.data)) as picture:
            facts["画布像素"] = picture.size
            facts["非透明区域"] = picture.convert("RGBA").getchannel("A").getbbox()
            if images:
                picture.thumbnail((640, 640))
                buffer = io.BytesIO()
                picture.save(buffer, format="PNG")
                url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
                return Preview(facts, {"type": "image_url", "image_url": {"url": url}})
        facts["限制"] = "未看图，只能根据尺寸和源文件判断"
    elif fmt == "html":
        from bs4 import BeautifulSoup

        page = BeautifulSoup(display.data.decode(), "html.parser")
        facts["离线正文"] = page.get_text(" ", strip=True)[:1600]
        facts["保留的原生交互元素"] = [n.name for n in page.select("details, input, select, textarea")][:30]
        facts["限制"] = "只检查了交付页面结构，未实际操作"
    else:
        facts["交付正文"] = display.data.decode("utf-8-sig")[:3600]
    return Preview(facts)


async def inspect_work(title: str, project: dict, config, *, audio: bytes = b"") -> Preview | None:
    edition = project["editions"][-1]
    try:
        return await asyncio.to_thread(
            _inspect,
            title,
            edition,
            audio,
            config.chat_multimodal,
            config.chat_api_format == "openai" and config.creative_audio_input_enabled,
        )
    except Exception as error:
        logger.info(f"[作品复看] format={edition['format']} error_type={type(error).__name__}")
        return None


def review_context(project: dict, thought: str) -> dict:
    editions = project["editions"]
    current = editions[-1]
    data = {
        "目标": project["goal"],
        "自己一直愿意做的部分": project.get("drive", ""),
        "这次的感受": thought,
        "版本": current["number"],
        "形式": current["format"],
        "形式取舍": project.get("intent"),
        "以往偏好": project.get("tastes", []),
        "上次复看": project.get("reviews", [])[-1:],
    }
    if current["format"] == "sound":
        data["原先的制作要求（不能当成听感）"] = current["body"]
    else:
        data["本版"] = current["body"]
    if project.get("observed"):
        data["上次实查"] = project["observed"]
    if len(editions) > 1:
        prior = editions[-2]
        data["上一版对照"] = {"格式": prior["format"], "材料节选": prior["body"][:600]}
    return data
