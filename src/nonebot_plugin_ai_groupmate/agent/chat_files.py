"""Import adapter-provided Alconna files into the conversation workspace."""
import json
import asyncio
import hashlib
from io import BytesIO
from uuid import uuid4
from typing import Any
from collections.abc import Callable

from nonebot.adapters import Bot, Event
from nonebot_plugin_alconna import File

from .reaction import is_onebot_context
from .web_fetch import download_public_url
from .file_workspace import MAX_FILE_BYTES, Artifact, FileTaskError, FileWorkspace, clean_filename

MAX_CHAT_FILES = 3
_download_gate = asyncio.Semaphore(2)
_pending: dict[str, set[asyncio.Future[None]]] = {}


def _metadata(file: File, extra: dict[str, Any] | None) -> dict[str, Any]:
    data = dict(getattr(file.origin, "data", {}) or {})
    data.update(extra or {})
    return data


def chat_file_source_key(file: File, message_id: str, index: int = 0) -> str:
    identity = ["platform-file", file.id] if file.id else ["message-file", message_id, index]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()


def chat_file_download_url(file: File) -> str:
    """OneBot's `file` field may be a filename which Alconna prefixes with HTTPS."""
    origin = file.origin
    if origin is not None and "onebot" in type(origin).__module__.lower():
        candidates = [origin.data.get("url"), origin.data.get("file")]
    else:
        candidates = [file.url]
    return next((value for value in candidates if isinstance(value, str) and value.startswith(("http://", "https://"))), "")


async def wait_for_chat_files(workspace: FileWorkspace) -> list[BaseException]:
    """A follow-up can arrive while the attachment message is still downloading."""
    pending = tuple(_pending.get(str(workspace.directory), ()))
    results = await asyncio.gather(*(asyncio.shield(item) for item in pending), return_exceptions=True)
    return [item for item in results if isinstance(item, BaseException)]


async def import_chat_file(
    file: File, workspace: FileWorkspace, *, bot: Bot | None, event: Event | None,
    message_id: str, index: int = 0, group_id: str | None = None, metadata: dict[str, Any] | None = None,
    save_received: Callable[..., Artifact] | None = None,
) -> Artifact:
    source_key = chat_file_source_key(file, message_id, index)
    data = _metadata(file, metadata)
    size = data.get("size", data.get("file_size"))
    if size is not None:
        try:
            if int(size) > MAX_FILE_BYTES:
                raise FileTaskError("file_too_large", "接收文件超过 10 MB 限制。")
        except (TypeError, ValueError) as error:
            if isinstance(error, FileTaskError):
                raise
            raise FileTaskError("invalid_file", "文件大小信息无效。") from None
    key = str(workspace.directory)
    completed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    completed.add_done_callback(lambda future: future.exception() if not future.cancelled() else None)
    _pending.setdefault(key, set()).add(completed)
    try:
        async def receive():
            if existing := await asyncio.to_thread(workspace.find_source, source_key):
                return existing
            async with _download_gate:
                return await _import(file, save_received or workspace.save, bot=bot, event=event, group_id=group_id, data=data, source_key=source_key)

        try:
            artifact = await asyncio.wait_for(
                receive(), timeout=30,
            )
        except asyncio.TimeoutError:
            raise FileTaskError("download_timeout", "聊天附件下载超时，可稍后重试或核对其他原件来源。") from None
        completed.set_result(None)
        return artifact
    except Exception as error:
        completed.set_exception(error)
        raise
    finally:
        if not completed.done():
            completed.cancel()
        _pending[key].discard(completed)
        if not _pending[key]:
            _pending.pop(key, None)


async def _import(file: File, save: Callable[..., Artifact], *, bot: Bot | None, event: Event | None, group_id: str | None, data: dict[str, Any], source_key: str) -> Artifact:
    if file.raw is not None:
        raw = file.raw.getvalue() if isinstance(file.raw, BytesIO) else file.raw
        return await asyncio.to_thread(save, raw, file.name, content_type=file.mimetype or "", source_key=source_key)
    url = chat_file_download_url(file)
    downloaded = None
    if url:
        try:
            downloaded = await download_public_url(url)
        except FileTaskError as error:
            if not (file.id and bot is not None and is_onebot_context(bot, event) and error.code in {"http_error", "download_failed"}):
                raise
            # OneBot download links can expire while the descriptor remains valid.
            url = ""
    if downloaded is None and file.id and bot is not None and is_onebot_context(bot, event):
        api = "get_group_file_url" if group_id is not None else "get_private_file_url"
        params: dict[str, Any] = {"file_id": file.id}
        if group_id is not None:
            params["group_id"] = group_id
            if data.get("busid") is not None:
                params["busid"] = data["busid"]
        try:
            response = await bot.call_api(api, **params)
            url = str(response.get("url") or "") if isinstance(response, dict) else ""
        except Exception:
            url = ""
        if not url:
            # Some OneBot implementations return a URL only from get_file.
            try:
                response = await bot.call_api("get_file", file_id=file.id)
                url = str(response.get("url") or "") if isinstance(response, dict) else ""
            except Exception:
                raise FileTaskError("chat_file_unavailable", "协议端未提供可用下载链接，请核对历史原图和本群文件。") from None
    if not url:
        # Never interpret received CQ data or protocol-server paths as local files.
        raise FileTaskError("chat_file_unavailable", "附件没有可用下载链接，不能读取协议端的本地路径。请先查原消息和本群文件。")
    downloaded = downloaded or await download_public_url(url)
    name = file.name if file.name not in {"file.bin", "media"} else downloaded.name
    return await asyncio.to_thread(save, downloaded.data, name, content_type=file.mimetype or downloaded.content_type, source_key=source_key)


async def import_chat_file_markers(files: list[File], workspace: FileWorkspace, *, bot: Bot, event: Event, message_id: str, group_id: str | None = None, metadata: dict[str, Any] | None = None) -> str:
    markers = []
    for index, file in enumerate(files[:MAX_CHAT_FILES]):
        name = json.dumps(clean_filename(file.name), ensure_ascii=False)
        try:
            await import_chat_file(file, workspace, bot=bot, event=event, message_id=message_id, index=index, group_id=group_id, metadata=metadata)
            markers.append(f"[用户上传文件] {name} 已保存到当前会话文件区；用 list_files 找到 file_id 后 read_file 读取。")
        except FileTaskError as error:
            markers.append(f"[用户上传文件] {name} 导入失败：{error}（{error.code}）")
        except Exception:
            markers.append(f"[用户上传文件] {name} 导入失败：下载或保存异常，请重新发送或提供公开链接。")
    if len(files) > MAX_CHAT_FILES:
        markers.append("单条消息只导入前 3 个文件，其余文件请分开发送。")
    return "\n".join(markers)


class GroupDirectory:
    """Opaque, one-turn selections from QQ. Browsing doesn't register, fetch or evict files."""

    def __init__(self, bot: Bot, event: Event | None, workspace: FileWorkspace):
        self.bot, self.event, self.workspace = bot, event, workspace
        self.folders: dict[str, str] = {"": ""}
        self.files: dict[str, dict] = {}
        self.pages: dict[str, list[dict]] = {}

    async def _load(self, folder: str) -> list[dict]:
        if self.workspace.is_private or folder not in self.folders:
            raise FileTaskError("unknown_folder", "仅能查看本次列出的本群目录。")
        if folder in self.pages:
            return self.pages[folder]
        if len(self.pages) >= 8:
            raise FileTaskError("directory_limit", "本轮查看的目录已达上限，请缩小范围。")
        group = self.workspace.session_id
        api = "get_group_files_by_folder" if folder else "get_group_root_files"
        params = {"folder_id": self.folders[folder]} if folder else {}
        try:
            response = await asyncio.wait_for(self.bot.call_api(api, group_id=int(group), **params), 10)
        except Exception:
            raise FileTaskError("directory_unavailable", "QQ 未能返回该目录，可核对历史附件和工作区。") from None
        if not isinstance(response, dict) or not any(isinstance(response.get(k), list) for k in ("files", "folders")):
            raise FileTaskError("directory_unavailable", "当前协议端未提供群文件目录。")
        rows: list[dict] = []
        for kind in ("file", "folder"):
            entries = response.get(kind + "s")
            if not isinstance(entries, list):
                continue
            for item in entries[:1000]:
                if not isinstance(item, dict) or str(item.get("group_id", group)) != group:
                    continue
                key = item.get(kind + "_id")
                if not isinstance(key, str) or not key or len(key) > 4096:
                    continue
                handle = "qq_" + uuid4().hex
                name = clean_filename(str(item.get(kind + "_name") or ""))
                if kind == "folder":
                    self.folders[handle] = key
                    rows.append({"folder": handle, "name": name})
                    continue
                owner = str(item.get("uploader") or "")
                try:
                    size = int(item["file_size"])
                    stamp = int(item.get("upload_time") or 0)
                    busid = int(item["busid"]) if item.get("busid") is not None else None
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                if size < 0 or not owner.isdigit() or owner == "0":
                    continue
                self.files[handle] = {"id": key, "name": name, "owner": owner, "size": size, "busid": busid}
                rows.append({"file_id": handle, "name": name, "size": size, "uploaded": stamp,
                             "mine": owner == self.workspace.user_id, "too_large": size > MAX_FILE_BYTES})
        self.pages[folder] = sorted(rows, key=lambda row: row.get("uploaded", 0), reverse=True)
        return self.pages[folder]

    async def page(self, query: str, folder: str, offset: int) -> dict:
        if offset < 0:
            raise FileTaskError("invalid_range", "offset 不能为负数。")
        items = await self._load(folder)
        query = query.strip().casefold()
        filtered = [row for row in items if query in row["name"].casefold() or "folder" in row]
        return {"items": filtered[offset:offset + 10], "next_offset": offset + 10 if offset + 10 < len(filtered) else None}

    async def get(self, handle: str) -> Artifact:
        entry = self.files.get(handle)
        if not entry:
            raise FileTaskError("unknown_file", "请从本轮 list_group_files 结果中选取文件。")
        ws = self.workspace
        owner = FileWorkspace(ws.root, session_id=ws.session_id, user_id=entry["owner"], bot_id=ws.bot_id, is_private=False)
        return await import_chat_file(
            File(id=entry["id"], name=entry["name"]), owner, bot=self.bot, event=self.event,
            message_id="", group_id=ws.session_id, metadata={"size": entry["size"], "busid": entry["busid"]},
        )
