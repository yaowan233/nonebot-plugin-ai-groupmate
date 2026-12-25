"""Sound only. Bot processes never receive Codex credentials, private URLs or task IDs."""

import re
import json
import asyncio
import hashlib
from typing import Literal
from pathlib import Path

from pydantic import Field, BaseModel
from nonebot.log import logger
from langchain_core.tools import tool

from ..concurrency import suspend_reply_for_image
from ..reply_guard import is_request_active
from .task_privacy import TaskAudience
from .tool_results import tool_failure, tool_skipped, tool_success
from .file_workspace import MAX_FILE_BYTES, FileTaskError, FileWorkspace
from ..runtime_config import get_runtime_config

Kind = Literal["instrumental", "effect", "ambience"]
RULES = ("Sound 只做原创纯音乐、音效和环境声，不模仿艺人或复刻已有歌曲，不生成歌词、人声或仿声。"
         "只描述要听到的声音和变化，不含身份、聊天原文、链接和私密信息。不要用代码或音符数组代替。")
GUIDE = ("如果声音最合适，也可以做声音作品，由你决定是否做、想打磨什么、何时分享。"
         "work_format=sound，work 填 JSON 对象，kind 选 instrumental/effect/ambience，"
         "description 描述声音、氛围、远近、音色和变化，seconds 为 1 到 30 的整数。"
         "制作完成后再复看并用 show 或 invite 留下分享意愿。别用 excerpt 发送制作描述。未听过不要声称听过。"
         "后续可以根据自己偏好的方向或群友的听感发展新版本。" + RULES)


class Brief(BaseModel):
    model_config = {"extra": "forbid", "strict": True, "str_strip_whitespace": True}
    kind: Kind
    description: str = Field(min_length=2, max_length=800, pattern=r"^[^\x00-\x1f]+$")
    seconds: int = Field(ge=1, le=30)


def socket_path() -> Path:
    from . import plugin_data_dir

    return plugin_data_dir / "sound" / "service.sock"


def available() -> bool:
    return get_runtime_config().agent_file_tools_enabled and socket_path().is_socket()


def project_guide() -> str:
    return GUIDE if available() else "当前不支持声音作品，不选 sound。"


def _key(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


async def _exchange(key: str, brief: Brief | None) -> tuple[str, bytes]:
    reader, writer = await asyncio.open_unix_connection(str(socket_path()), limit=1024)
    try:
        request = {"key": key, "brief": brief.model_dump() if brief else None}
        writer.write(json.dumps(request, ensure_ascii=False).encode() + b"\n")
        await writer.drain()
        info = json.loads(await reader.readline())
        if info["status"] in ("pending", "missing", "blocked", "limit", "failed", "unknown"):
            return info["status"], b""
        size = info["size"]
        if info["status"] != "ready" or type(size) is not int or not 0 < size <= MAX_FILE_BYTES:
            raise ValueError
        data = await reader.readexactly(size)
        if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise ValueError
        return "ready", data
    finally:
        writer.close()
        await writer.wait_closed()


async def exchange(key: str, brief: Brief | None = None) -> tuple[str, bytes]:
    if not available():
        return "unavailable", b""
    try:
        return await asyncio.wait_for(_exchange(key, brief), 6)
    except (OSError, EOFError, ValueError, KeyError, TypeError, asyncio.TimeoutError) as error:
        logger.warning(f"[Sound] transport error={type(error).__name__}")
        return "unknown", b""


async def project_audio(bot_id: str, group: str, edition: dict, *, submit: bool = False) -> bytes:
    """No on-demand generation at send time. A stale opportunity costs nothing."""
    _, data = await project_result(bot_id, group, edition, submit=submit)
    return data


async def project_result(bot_id: str, group: str, edition: dict, *, submit: bool = False) -> tuple[str, bytes]:
    if edition["format"] != "sound" or not available():
        return "unavailable", b""
    try:
        brief = Brief.model_validate_json(edition["body"])
        if group and await TaskAudience(bot_id, group, False).check(brief.description, group, False):
            return "blocked", b""
        key = _key("edition", bot_id, group, edition["at"], edition["digest"])
        status, data = await exchange(key, brief if submit else None)
        if submit or status not in ("pending", "ready"):
            logger.info(f"[Sound] project status={status}")
        return status, data
    except Exception as error:
        logger.warning(f"[Sound] project error={type(error).__name__}")
        return "failed", b""


def create_sound_tools(db, workspace: FileWorkspace, request_id: str | None):
    from uuid import uuid4

    attempted = False
    scope = ("request", workspace.bot_id, workspace.session_id, str(workspace.is_private), workspace.user_id)

    async def active() -> bool:
        return not request_id or await is_request_active(workspace.session_id, request_id)

    async def receive(ticket: str, brief: Brief | None) -> str:
        if not re.fullmatch("[0-9a-f]{32}", ticket) or not await active():
            return tool_skipped("invalid_sound_request", "本轮已结束或编号无效。")
        key = _key(*scope, ticket)
        await db.commit()
        async with suspend_reply_for_image():
            status, data = await exchange(key, brief)
            deadline = asyncio.get_running_loop().time() + (115 if brief else 6)
            while status == "pending" and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(3)
                status, data = await exchange(key)
        if not await active():
            return tool_skipped("request_expired", "本轮已结束，未发送。")
        if status == "pending":
            return tool_success("sound_pending", "声音还在制作，只能用 get_sound 查询，勿重新生成。", data={"ticket": ticket})
        if status != "ready":
            return tool_failure("sound_" + status, "没有取得可交付的声音。不要重试或换方式生成。", retryable=False)
        try:
            artifact = await asyncio.to_thread(workspace.save, data, "sound.wav", content_type="audio/wav",
                                               source_key="sound:" + key)
        except FileTaskError as error:
            return tool_failure(error.code, "声音已完成，腾出空间后用 get_sound 取回。", data={"ticket": ticket})
        return tool_success("sound_ready", "已保存，未发送。用 send_file 发送，as_voice=true 可作语音。", data=artifact.public())

    @tool("generate_sound")
    async def generate_sound(kind: Kind, description: str, seconds: int = 8) -> str:
        """用 Sound 制作原创纯音乐、音效或环境声。只描述声音、时间变化和听感，1 到 30 秒。每轮限一件。"""
        nonlocal attempted
        if attempted:
            return tool_skipped("sound_attempted", "本轮已经提交过，别重复生成。")
        try:
            brief = Brief(kind=kind, description=description, seconds=seconds)
        except ValueError:
            return tool_failure("invalid_sound", "请提供简洁的声音描述和 1–30 秒的整数时长。")
        if await TaskAudience(workspace.bot_id, workspace.session_id, workspace.is_private).check(
            brief.description, workspace.session_id, workspace.is_private,
        ):
            return tool_failure("private_material", "不可把私密素材传给声音服务。")
        if attempted:
            return tool_skipped("sound_attempted", "本轮已提交。")
        attempted = True
        ticket = _key(*scope, request_id)[:32] if request_id else uuid4().hex
        return await receive(ticket, brief)

    @tool("get_sound")
    async def get_sound(ticket: str) -> str:
        """取回本人在本会话中已提交的声音，用 generate_sound 返回的 ticket，不会重新生成。"""
        return await receive(ticket, None)

    return [generate_sound, get_sound]
