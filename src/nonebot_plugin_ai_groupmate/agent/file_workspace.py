"""Bounded, persistent artifacts addressed by opaque IDs, never model-supplied paths."""

from __future__ import annotations

import os
import re
import json
import time
import uuid
import hashlib
import threading
from copy import copy
from pathlib import Path
from contextlib import suppress
from dataclasses import asdict, dataclass
from collections.abc import Iterable, Sequence

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_SCOPE_BYTES = 50 * 1024 * 1024
MAX_SCOPE_FILES = 30
FILE_TTL_SECONDS = 24 * 3600
# Give concurrent edits and deliveries a working set even under pressure.
RECENT_USE_SECONDS = 10 * 60
STORE_LOCK = threading.RLock()
_pending_files: dict[Path, frozenset[str]] = {}
_FILE_ID = re.compile(r"^[0-9a-f]{32}$")
_SCOPE_ID = re.compile(r"^[0-9a-f]{64}$")


class FileTaskError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def clean_filename(name: str) -> str:
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r'[\x00-\x1f<>:"|?*]', "_", name).strip(" .")
    if not name:
        name = "download.bin"
    suffix = Path(name).suffix[:15]
    return name if len(name) <= 100 else name[:100 - len(suffix)] + suffix


@dataclass(frozen=True)
class Artifact:
    file_id: str
    name: str
    size: int
    created_at: float
    content_type: str = ""
    source_url: str = ""
    source_key: str = ""
    owner_key: str = ""

    def public(self) -> dict:
        data = asdict(self)
        data.pop("source_key", None)
        data.pop("owner_key", None)
        return {**data, "expires_at": self.created_at + FILE_TTL_SECONDS}


def protect_pending_files(root: Path, file_ids: Iterable[str]) -> None:
    """Replace the snapshot from the durable queues, including jobs awaiting delivery."""
    with STORE_LOCK:
        _pending_files[root.resolve()] = frozenset(file_ids)


def _remove_retired(folder: Path) -> None:
    # A platform may still hold a handle. The next sweep retries detached entries.
    with suppress(OSError):
        for name in ("data", "metadata.json"):
            path = folder / name
            if path.is_file() and not path.is_symlink():
                path.unlink()
        folder.rmdir()


def _artifact_dirs(root: Path, *, sweep: bool = False):
    if not root.exists():
        return
    for scope in root.iterdir():
        if scope.is_symlink() or not scope.is_dir() or not _SCOPE_ID.fullmatch(scope.name):
            continue
        for folder in scope.iterdir():
            if folder.is_symlink() or not folder.is_dir():
                continue
            if _FILE_ID.fullmatch(folder.name):
                yield folder
            elif sweep and re.fullmatch(r"\.retired-[0-9a-f]{32}", folder.name):
                _remove_retired(folder)


def cleanup_workspace(root: Path) -> None:
    """Remove expired artifacts only; unrelated paths and symlinks are untouched."""
    with STORE_LOCK:
        now = time.time()
        for folder in _artifact_dirs(root, sweep=True):
            if now - folder.stat().st_mtime <= FILE_TTL_SECONDS:
                continue
            for name in ("data", "metadata.json"):
                path = folder / name
                if path.is_file() and not path.is_symlink():
                    path.unlink(missing_ok=True)
            try:
                folder.rmdir()
            except OSError:
                pass


def _old_scope(bot: str, session: str, user: str, private: bool) -> str:
    return hashlib.sha256(json.dumps([bot, session, user, private], ensure_ascii=False).encode()).hexdigest()


def _owner(session: str, user: str) -> str:
    return hashlib.sha256(json.dumps([session, user]).encode()).hexdigest()


def _adopt_entries(source: Path, target: Path, owner: str, *, inbox: bool) -> None:
    """Move only recognized v1 entries. Never follow links or replace another file."""
    if (source.parent.is_symlink() or source.is_symlink() or target.is_symlink() or not source.is_dir()):
        return
    for entry in source.iterdir():
        file_id = entry.stem if inbox else entry.name
        destination = target / entry.name
        if (not _FILE_ID.fullmatch(file_id) or entry.is_symlink()
                or destination.is_symlink() or destination.exists()):
            continue
        if inbox:
            if entry.suffix != ".json" or not entry.is_file():
                continue
            metadata = entry
        else:
            if not entry.is_dir() or {p.name for p in entry.iterdir()} != {"metadata.json", "data"}:
                continue
            if (entry / "data").is_symlink() or not (entry / "data").is_file():
                continue
            metadata = entry / "metadata.json"
        if metadata.is_symlink() or not metadata.is_file() or metadata.stat().st_size > 16384:
            continue
        try:
            record = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict) or record.get("file_id") != file_id or record.get("owner_key", owner) != owner:
            continue
        record["owner_key"] = owner
        encoded = json.dumps(record, ensure_ascii=False).encode()
        if len(encoded) > 16384:
            continue
        target.mkdir(parents=True, exist_ok=True)
        original = entry.stat()
        temp = metadata.with_suffix("." + uuid.uuid4().hex + ".tmp")
        try:
            with temp.open("xb") as output:
                output.write(encoded)
            temp.replace(metadata)
            os.utime(entry, ns=(original.st_atime_ns, original.st_mtime_ns))
            entry.rename(destination)
        finally:
            temp.unlink(missing_ok=True)
    try:
        source.rmdir()
    except OSError:
        pass


class FileWorkspace:
    def __init__(self, root: Path, *, session_id: str, user_id: str, bot_id: str, is_private: bool,
                 peer_bot_ids: Iterable[str] | None = None, manage_group_files: bool = False,
                 group_member_ids: Iterable[str] = ()):
        self.root = root.resolve()
        self.session_id = session_id
        self.user_id = user_id
        self.bot_id = bot_id
        self.is_private = is_private
        self.owner_key = _owner(session_id, user_id)
        self.manage_group_files = manage_group_files and not is_private
        if peer_bot_ids is None:
            from nonebot import get_bots

            connected = get_bots()
            peer_bot_ids = connected if bot_id in connected else ()
        self._legacy_bots = {bot_id, *map(str, peer_bot_ids)} if not is_private else set()
        self._legacy_members = group_member_ids
        # Group artifacts must survive both a change of speaker and Bot routing.
        # Keep the private directory scheme byte-for-byte compatible.
        publication_scope = [True, session_id, user_id, bot_id] if is_private else [False, session_id]
        scope_id = hashlib.sha256(json.dumps(publication_scope, ensure_ascii=False).encode()).hexdigest()
        self.directory = self.root / (_old_scope(bot_id, session_id, user_id, True) if is_private else scope_id)
        self.directories = (self.directory,)
        self.publication_directory = self.root / "published_images" / scope_id

    def adopt_legacy(self) -> None:
        """The old hash has no reverse index. Only derive it from real group identities."""
        if not self._legacy_bots:
            return
        with STORE_LOCK:
            incoming = self.root / "_incoming"
            if self.root.is_dir():
                # Scan each parent once instead of probing several paths per group member.
                scopes = {entry.name for entry in self.root.iterdir() if _SCOPE_ID.fullmatch(entry.name)}
                pending = ({entry.name for entry in incoming.iterdir() if _SCOPE_ID.fullmatch(entry.name)}
                           if not incoming.is_symlink() and incoming.is_dir() else set())
                scopes.discard(self.directory.name)
                pending.discard(self.directory.name)
                for member in {self.user_id, *self._legacy_members}:
                    if not scopes and not pending:
                        break
                    for bot in self._legacy_bots:
                        key = _old_scope(bot, self.session_id, member, False)
                        if key in scopes:
                            _adopt_entries(self.root / key, self.directory, _owner(self.session_id, member), inbox=False)
                            scopes.remove(key)
                        if key in pending:
                            _adopt_entries(incoming / key, incoming / self.directory.name, _owner(self.session_id, member), inbox=True)
                            pending.remove(key)
            self._legacy_bots.clear()

    def _folder(self, file_id: str) -> Path:
        if not _FILE_ID.fullmatch(file_id):
            raise FileTaskError("file_not_found", "请使用当前会话文件列表中的 file_id，不能传文件路径。")
        self.adopt_legacy()
        for directory in self.directories:
            folder = directory / file_id
            if directory.is_symlink() or folder.is_symlink() or not folder.resolve().is_relative_to(self.root):
                continue
            if folder.is_dir():
                return folder
        folder = self.directory / file_id
        if self.directory.is_symlink() or folder.is_symlink() or not folder.resolve().is_relative_to(self.root):
            raise FileTaskError("file_not_found", "该文件不可访问。")
        return folder

    def get(self, file_id: str) -> Artifact:
        return self._load(self._folder(file_id))

    @staticmethod
    def _load(folder: Path) -> Artifact:
        try:
            metadata, data = folder / "metadata.json", folder / "data"
            if metadata.is_symlink() or data.is_symlink() or not metadata.is_file() or not data.is_file():
                raise OSError("invalid artifact")
            if metadata.stat().st_size > 16384:
                raise OSError("metadata too large")
            artifact = Artifact(**json.loads(metadata.read_text(encoding="utf-8")))
            if artifact.file_id != folder.name:
                raise OSError("invalid file id")
            if time.time() >= artifact.created_at + FILE_TTL_SECONDS:
                raise FileTaskError("file_expired", "文件已过期，请重新发送或生成。")
            if data.stat().st_size != artifact.size or artifact.size > MAX_FILE_BYTES:
                raise OSError("size mismatch")
            return artifact
        except FileTaskError:
            raise
        except (OSError, ValueError, TypeError):
            raise FileTaskError("file_not_found", "文件不存在、已过期，或不属于当前会话。请先 list_files 或重新下载。") from None

    def path(self, file_id: str) -> Path:
        with STORE_LOCK:
            folder = self._folder(file_id)
            self._load(folder)
            # Metadata mtime tracks use across restarts. TTL still follows creation.
            now = time.time()
            os.utime(folder / "metadata.json", (now, now))
            return folder / "data"

    def read(self, file_id: str) -> bytes:
        with STORE_LOCK:
            return self.path(file_id).read_bytes()

    def _publication_path(self, file_id: str, message_id: str | None = None) -> Path:
        if not _FILE_ID.fullmatch(file_id) or message_id == "" or message_id == "unknown":
            raise FileTaskError("published_image_not_found", "没有这条消息对应的已发送图片。")
        name = hashlib.sha256(json.dumps([message_id, file_id]).encode()).hexdigest() + ".json"
        path = self.publication_directory / name
        if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink() or not path.resolve().is_relative_to(self.root):
            raise FileTaskError("published_image_not_found", "已发送图片的关联不可访问。")
        return path

    def publish_image(self, file_id: str, message_id: str) -> None:
        """Called only after a validated native image was actually delivered."""
        with STORE_LOCK:
            self.path(file_id)
            path = self._publication_path(file_id, message_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            for old in path.parent.glob("*.json"):
                if not old.is_symlink() and time.time() - old.stat().st_mtime > FILE_TTL_SECONDS:
                    old.unlink(missing_ok=True)
            record = {"file_id": file_id, "message_id": message_id, "directory": self._folder(file_id).parent.name}
            for index in (path, self._publication_path(file_id)):
                temporary = index.with_suffix("." + uuid.uuid4().hex + ".tmp")
                temporary.write_text(json.dumps(record), encoding="utf-8")
                temporary.replace(index)

    def _publication_record(self, file_id: str, message_id: str | None) -> tuple[dict, float]:
        path = self._publication_path(file_id, message_id)
        stat = path.stat()
        if stat.st_size > 1024:
            raise ValueError("invalid publication")
        record = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(record, dict) or record.get("file_id") != file_id
                or not isinstance(record.get("message_id"), str)
                or (message_id is not None and record.get("message_id") != message_id)
                or not isinstance(record.get("directory"), str) or not _SCOPE_ID.fullmatch(record["directory"])):
            raise ValueError("invalid publication")
        return record, stat.st_mtime

    def publication_info(self, file_id: str) -> tuple[str, float] | None:
        """Inspect the latest acknowledgement without treating a listing as file use."""
        try:
            record, sent_at = self._publication_record(file_id, None)
            return record["message_id"], sent_at
        except (OSError, ValueError, TypeError):
            return None

    def read_published_image(self, file_id: str, message_id: str | None = None) -> bytes:
        """Read only an artifact published under this exact conversation/message."""
        try:
            record, _ = self._publication_record(file_id, message_id)
            self.adopt_legacy()
            published = copy(self)
            published.directory = self.root / record["directory"]
            published.directories = (published.directory, self.directory)
            return published.read(file_id)  # Includes the original expiry/path checks.
        except FileTaskError as error:
            if error.code == "file_expired":
                raise
            raise FileTaskError("published_image_not_found", "这条消息的图片未登记或不属于当前会话。") from None
        except (OSError, ValueError, TypeError, AttributeError):
            raise FileTaskError("published_image_not_found", "这条消息的图片未登记、已过期或不属于当前会话。") from None

    def list(self) -> list[Artifact]:
        with STORE_LOCK:
            self.adopt_legacy()
            artifacts = {}
            for directory in self.directories:
                if not directory.exists() or directory.is_symlink():
                    continue
                for folder in directory.iterdir():
                    try:
                        artifacts[folder.name] = self.get(folder.name)
                    except FileTaskError:
                        continue
            return sorted(artifacts.values(), key=lambda item: item.created_at, reverse=True)

    def find_source(self, source_key: str) -> Artifact | None:
        return next((item for item in self.list() if item.source_key == source_key), None)

    def _limits(self) -> tuple[int, int, int]:
        from ..runtime_config import get_runtime_config

        config = get_runtime_config()
        total = config.agent_workspace_total_mib * 1024 * 1024
        if self.is_private:
            return MAX_SCOPE_FILES, MAX_SCOPE_BYTES, total
        return config.agent_workspace_group_files, config.agent_workspace_group_mib * 1024 * 1024, total

    def _store_bytes(self) -> int:
        # The next save reclaims expired entries before the capacity check.
        cutoff = time.time() - FILE_TTL_SECONDS
        used = 0
        for folder in _artifact_dirs(self.root):
            data = folder / "data"
            if folder.stat().st_mtime >= cutoff and not data.is_symlink() and data.is_file():
                used += data.stat().st_size
        return used

    def usage(self, current: Sequence[Artifact] | None = None) -> dict:
        with STORE_LOCK:
            current = self.list() if current is None else current
            max_files, max_bytes, total = self._limits()
            used = sum(item.size for item in current)
            return {"scope": "private" if self.is_private else "group",
                    "used_files": len(current), "max_files": max_files,
                    "remaining_files": max(0, max_files - len(current)),
                    "used_bytes": used, "max_bytes": max_bytes,
                    "remaining_bytes": max(0, min(max_bytes - used, total - self._store_bytes()))}

    def can_delete(self, owner_key: str) -> bool:
        return self.is_private or self.manage_group_files or self.owner_key == owner_key

    def delete(self, file_id: str) -> Artifact:
        with STORE_LOCK:
            item = self.get(file_id)
            if not self.can_delete(item.owner_key):
                raise FileTaskError("delete_forbidden", "只能删除自己的文件，其他成员的文件请让群主或管理员清理。")
            folder = self._folder(file_id)
            if {p.name for p in folder.iterdir()} != {"data", "metadata.json"}:
                raise FileTaskError("delete_failed", "文件目录异常，已停止删除。")
            (folder / "data").unlink()
            (folder / "metadata.json").unlink()
            folder.rmdir()
            return item

    def _reclaim_plan(self, current: Sequence[Artifact], count: int, size: int) -> list[Path]:
        """Plan under STORE_LOCK. Satisfy the local limit first, then any remaining store-wide deficit."""
        max_files, max_bytes, total = self._limits()
        if count > max_files or size > min(max_bytes, total):
            raise FileTaskError("workspace_full", "本次输出超过工作区容量，请减少文件数或缩小文件。")
        need_count = len(current) + count - max_files
        need_bytes = sum(item.size for item in current) + size - max_bytes
        global_bytes = self._store_bytes() + size - total
        cutoff = time.time() - RECENT_USE_SECONDS
        pending = _pending_files.get(self.root, frozenset())
        plan: list[Path] = []

        def eligible(folders: Iterable[Path]):
            candidates = []
            for folder in folders:
                if folder.name in pending:
                    continue
                try:
                    item = self._load(folder)
                    last = max(item.created_at, (folder / "metadata.json").stat().st_mtime)
                    if last > cutoff or {p.name for p in folder.iterdir()} != {"data", "metadata.json"}:
                        continue
                    candidates.append((last, item.created_at, folder, item.size))
                except (FileTaskError, OSError):
                    continue
            return sorted(candidates)

        if need_count > 0 or need_bytes > 0:
            for _, _, folder, length in eligible(self._folder(item.file_id) for item in current):
                if not length and need_count <= 0:
                    continue
                plan.append(folder)
                need_count -= 1
                need_bytes -= length
                global_bytes -= length
                if need_count <= 0 and need_bytes <= 0:
                    break
            else:
                raise FileTaskError("workspace_full", "当前工作区已满，近期使用的文件已保护。请稍后再试，或用 list_files 和 delete_file 清理自己的文件。")
        if global_bytes > 0:
            reserved = set(plan)
            for _, _, folder, length in eligible(f for f in _artifact_dirs(self.root) if f not in reserved):
                if not length:
                    continue
                plan.append(folder)
                global_bytes -= length
                if global_bytes <= 0:
                    break
            else:
                raise FileTaskError("workspace_full", "Bot 文件总空间已满，暂无足够的闲置文件可清理。请稍后再试。")
        return plan

    @staticmethod
    def _retire(plan: Sequence[Path]) -> None:
        """Only detach old entries after the complete replacement was written."""
        moved = []
        try:
            for folder in plan:
                retired = folder.with_name(".retired-" + uuid.uuid4().hex)
                folder.rename(retired)
                moved.append((folder, retired))
        except OSError:
            for folder, retired in reversed(moved):
                retired.rename(folder)
            raise
        for _, retired in moved:
            _remove_retired(retired)

    def _write(self, data: bytes, name: str, *, content_type: str = "", source_url: str = "", source_key: str = "",
               owner_key: str | None = None) -> Artifact:
        artifact = Artifact(uuid.uuid4().hex, clean_filename(name), len(data), time.time(), content_type[:200],
                            source_url[:4096], source_key, self.owner_key if owner_key is None else owner_key)
        folder = self._folder(artifact.file_id)
        folder.mkdir(parents=True, exist_ok=False)
        try:
            (folder / "data").write_bytes(data)
            (folder / "metadata.json").write_text(json.dumps(asdict(artifact), ensure_ascii=False), encoding="utf-8")
        except BaseException:
            (folder / "data").unlink(missing_ok=True)
            (folder / "metadata.json").unlink(missing_ok=True)
            folder.rmdir()
            raise
        return artifact

    def save(self, data: bytes, name: str, *, content_type: str = "", source_url: str = "", source_key: str = "",
             owner_key: str | None = None) -> Artifact:
        if len(data) > MAX_FILE_BYTES:
            raise FileTaskError("file_too_large", "单个文件不能超过 10 MB。")
        with STORE_LOCK:
            cleanup_workspace(self.root)
            current = self.list()
            if source_key and (existing := next((item for item in current if item.source_key == source_key), None)):
                self.path(existing.file_id)
                return existing
            plan = self._reclaim_plan(current, 1, len(data))
            item = self._write(data, name, content_type=content_type, source_url=source_url, source_key=source_key, owner_key=owner_key)
            try:
                self._retire(plan)
            except OSError:
                _remove_retired(self._folder(item.file_id))
                raise
            return item

    def save_outputs(self, outputs: Sequence[tuple[str, bytes]]) -> Sequence[Artifact]:
        """Reserve space for the whole run so a failed export leaves no hidden partial results."""
        if not outputs:
            return []
        if any(len(data) > MAX_FILE_BYTES for _, data in outputs):
            raise FileTaskError("file_too_large", "单个文件不能超过 10 MB。")
        with STORE_LOCK:
            cleanup_workspace(self.root)
            plan = self._reclaim_plan(self.list(), len(outputs), sum(len(data) for _, data in outputs))
            created = []
            try:
                for name, data in outputs:
                    created.append(self._write(data, name))
                self._retire(plan)
            except BaseException:
                for item in created:
                    self.delete(item.file_id)
                raise
            return created
