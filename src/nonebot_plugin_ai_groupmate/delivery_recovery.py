"""Durably reconcile acknowledged deliveries without sending a message again."""

import os
import re
import time
import uuid
import asyncio
from typing import Any, cast
from pathlib import Path
from datetime import datetime, timedelta

from nonebot import get_bots
from pydantic import Field, BaseModel
from sqlalchemy import Select, CursorResult, delete
from nonebot.log import logger
from nonebot_plugin_orm import get_session
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.dialects.postgresql import insert as pg_insert

from .model import ChatHistory, StructuredMessage, DeliveryRecoveryReceipt
from .agent.file_workspace import FILE_TTL_SECONDS, FileTaskError, FileWorkspace

_ID = re.compile(r"^[0-9a-f]{32}$")
_TEMP_NAME = re.compile(r"^[0-9a-f]{32}\.[0-9a-f]{32}\.tmp$")
MAX_JOURNAL_BYTES = 262144
MAX_RECOVERY_ATTEMPTS = 5
_ARCHIVE_REASONS = ("conflict", "invalid", "exhausted")


class DeliveryConflict(ValueError):
    """An acknowledged send cannot safely be merged into another snapshot."""


class InvalidPublication(ValueError):
    """A malformed image reference cannot be repaired by replaying the journal."""


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class HistoryEntry(BaseModel):
    session_id: str
    user_id: str
    user_name: str
    content: str
    media_id: int | None = None
    created_at: datetime

    def to_row(self) -> ChatHistory:
        return ChatHistory(session_id=self.session_id, user_id=self.user_id, user_name=self.user_name,
                           content_type="bot", content=self.content, media_id=self.media_id, created_at=self.created_at)


class Publication(BaseModel):
    session_id: str
    user_id: str
    bot_id: str
    is_private: bool
    file_id: str
    message_id: str


class StructuredDelivery(BaseModel):
    platform: str
    scope: str
    session_id: str
    platform_id: str
    sender_id: str
    sender_name: str
    bot_id: str
    reply_to_id: str | None = None
    parts: list[dict[str, str]]
    created_at: datetime


class RecoveryRecord(BaseModel):
    receipt_id: str
    entries: list[HistoryEntry] = Field(min_length=1, max_length=32)
    publication: Publication | None = None
    publications: list[Publication] = Field(default_factory=list, max_length=10)
    structured: StructuredDelivery | None = None
    attempts: int = Field(default=0, ge=0)


def write_recovery(root: Path, record: RecoveryRecord, *, due_at: float | None = None) -> Path:
    if not _ID.fullmatch(record.receipt_id):
        raise ValueError("invalid recovery id")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if root.is_symlink():
        raise OSError("unsafe recovery directory")
    data = record.model_dump_json().encode("utf-8")
    if len(data) > MAX_JOURNAL_BYTES:
        raise ValueError("recovery record too large")
    target = root / (record.receipt_id + ".json")
    temporary = root / (record.receipt_id + "." + uuid.uuid4().hex + ".tmp")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if due_at is not None:
            # Set the deadline on our private staging file, before atomic replacement.
            os.utime(temporary, (due_at, due_at))
        os.replace(temporary, target)
        try:
            _sync_directory(root)
        except OSError as error:
            # The file is already visible. Still use its receipt marker so a
            # later replay cannot duplicate history if directory sync failed.
            logger.warning(f"恢复目录同步失败 error_type={type(error).__name__}")
    finally:
        temporary.unlink(missing_ok=True)
    return target


def delete_recovery(path: Path) -> None:
    path.unlink(missing_ok=True)
    _sync_directory(path.parent)


def _matches_parts(incoming: list[dict], outgoing: list[dict[str, str]], *, peer: bool) -> bool:
    if not peer and incoming == outgoing:
        return True
    if not incoming or len(incoming) != len(outgoing):
        return False
    evidence = False
    for left, right in zip(incoming, outgoing):
        kind = right.get("type")
        if kind != left.get("type"):
            return False
        if kind == "image":
            # A received image carries a source hash, a sent one may only have a workspace ID.
            for key in ("media_id", "source_hash", "file_id"):
                if left.get(key) and right.get(key):
                    if left[key] != right[key]:
                        return False
                    evidence = True
        elif kind == "mention":
            if not right.get("target") or left.get("target") != right["target"]:
                return False
        elif left != right:
            return False
        elif kind == "text" and right.get("text", "").strip():
            evidence = True
    return evidence or not peer


def _reconcile(existing: StructuredMessage, item: StructuredDelivery) -> None:
    """Keep the actual sender and received media. Never promote an arbitrary sender to a bot."""
    from .structured_message import adapter_name

    peer = existing.sender_id != item.sender_id
    if (existing.sender_kind != "bot" or existing.reply_to_id != item.reply_to_id
            or not _matches_parts(existing.parts, item.parts, peer=peer)):
        raise DeliveryConflict
    if peer:
        if (item.scope != "group" or existing.bot_id != item.sender_id or item.bot_id != item.sender_id
                or abs((existing.created_at - item.created_at).total_seconds()) > 60):
            raise DeliveryConflict
        bots = get_bots()
        for account in (item.sender_id, existing.sender_id):
            bot = bots.get(account)
            if bot is None:
                # A peer can still be reconnecting after a restart.
                raise RuntimeError("waiting for bot identity")
            if str(bot.self_id) != account or adapter_name(bot) != item.platform:
                raise DeliveryConflict
    # An echo can arrive before the transport returns. Fill missing references only.
    parts = [dict(part) for part in existing.parts]
    for part, sent in zip(parts, item.parts):
        if part.get("type") == "image":
            if sent.get("media_id"):
                part.setdefault("media_id", sent["media_id"])
            if sent.get("file_id") and time.time() < item.created_at.timestamp() + FILE_TTL_SECONDS:
                part.setdefault("file_id", sent["file_id"])
    if parts != existing.parts:
        existing.parts = parts


async def apply_history(db: Any, record: RecoveryRecord) -> bool:
    """Insert a receipt and all compatibility rows atomically, once per receipt."""
    dialect = db.get_bind().dialect.name
    if dialect not in {"sqlite", "postgresql"}:
        raise RuntimeError("unsupported database for delivery recovery")
    insert = sqlite_insert if dialect == "sqlite" else pg_insert
    result = await db.execute(insert(DeliveryRecoveryReceipt).values(
        receipt_id=record.receipt_id, created_at=datetime.now(),
    ).on_conflict_do_nothing(index_elements=["receipt_id"]))
    if cast(CursorResult[Any], result).rowcount:
        for entry in record.entries:
            db.add(entry.to_row())
    structured_saved = True
    conflict = False
    if record.structured is not None:
        # History and its idempotency marker survive a structured-only failure;
        # keep the journal so the optional snapshot can be reconciled later.
        try:
            async with db.begin_nested():
                from .structured_message import record_inbound
                inserted = await record_inbound(db, **record.structured.model_dump(), sender_kind="bot")
                if not inserted:
                    item = record.structured
                    existing = await db.scalar(Select(StructuredMessage).where(
                        StructuredMessage.platform == item.platform, StructuredMessage.scope == item.scope,
                        StructuredMessage.session_id == item.session_id, StructuredMessage.platform_id == item.platform_id,
                    ))
                    if existing is None:
                        raise RuntimeError("structured delivery missing")
                    _reconcile(existing, item)
        except DeliveryConflict:
            conflict = True
        except Exception as error:
            structured_saved = False
            logger.warning(f"恢复发送结构化记录失败 error_type={type(error).__name__}")
    await db.commit()
    if conflict:
        raise DeliveryConflict
    return structured_saved


def apply_publication(agent_files: Path, publication: Publication) -> None:
    if not _ID.fullmatch(publication.file_id) or not publication.message_id or publication.message_id == "unknown":
        raise InvalidPublication("invalid publication")
    workspace = FileWorkspace(agent_files, session_id=publication.session_id, user_id=publication.user_id,
                              bot_id=publication.bot_id, is_private=publication.is_private, peer_bot_ids=())
    workspace.publish_image(publication.file_id, publication.message_id)


def _restore_publications(agent_files: Path, record: RecoveryRecord) -> None:
    items = ([record.publication] if record.publication else []) + record.publications
    for item in items:
        try:
            apply_publication(agent_files, item)
        except FileTaskError as error:
            # A cleaned-up original cannot be recreated by replaying a receipt.
            expired = all(time.time() >= entry.created_at.timestamp() + FILE_TTL_SECONDS for entry in record.entries)
            if error.code == "file_expired" or (error.code == "file_not_found" and expired):
                continue
            raise


def _archive(path: Path, reason: str) -> None:
    folder = path.parent / "archive"
    for directory in (folder, folder / reason):
        if directory.is_symlink():
            raise OSError("unsafe recovery archive")
        directory.mkdir(mode=0o700, exist_ok=True)
    target = folder / reason / path.name
    if target.exists() or target.is_symlink():
        target = target.with_suffix(f".{uuid.uuid4().hex}.json")
    path.rename(target)
    _sync_directory(target.parent)
    _sync_directory(path.parent)
    logger.warning(f"发送回执已归档 receipt_id={path.stem} reason={reason}")


def _reschedule(path: Path, record: RecoveryRecord | None, error: Exception) -> None:
    if isinstance(error, DeliveryConflict):
        _archive(path, "conflict")
    elif record is None or isinstance(error, InvalidPublication):
        _archive(path, "invalid")
    elif record.attempts + 1 >= MAX_RECOVERY_ATTEMPTS:
        _archive(path, "exhausted")
    else:
        delay = 300 * 2**record.attempts
        record.attempts += 1
        try:
            write_recovery(path.parent, record, due_at=time.time() + delay)
        except ValueError:
            # A legacy receipt can already be at the size limit before adding the counter.
            _archive(path, "invalid")
            return
        logger.warning(f"恢复发送记录暂缓 receipt_id={path.stem} attempt={record.attempts} delay={delay} error_type={type(error).__name__}")


async def recover_pending(root: Path, agent_files: Path, *, limit: int = 20) -> int:
    """Replay local metadata only. This function never invokes a transport."""
    if not root.is_dir() or root.is_symlink():
        return 0
    for path in list(root.glob("*.tmp"))[:limit]:
        try:
            if not path.is_symlink() and _TEMP_NAME.fullmatch(path.name) and path.stat().st_mtime < time.time() - 86400:
                path.unlink(missing_ok=True)
        except OSError:
            pass
    recovered = 0
    candidates = []
    for path in root.glob("*.json"):
        try:
            if not path.is_symlink() and _ID.fullmatch(path.stem):
                candidates.append((path.stat().st_mtime, path))
        except OSError:
            continue
    for due_at, path in sorted(candidates)[:limit]:
        if due_at > time.time():
            break
        record = None
        try:
            if path.stat().st_size > MAX_JOURNAL_BYTES:
                raise ValueError("recovery record too large")
            parsed = RecoveryRecord.model_validate_json(path.read_bytes())
            if parsed.receipt_id != path.stem:
                raise ValueError("recovery id mismatch")
            record = parsed
            async with get_session() as db:
                structured_saved = await apply_history(db, record)
            if record.publication or record.publications:
                await asyncio.to_thread(_restore_publications, agent_files, record)
            if not structured_saved:
                raise RuntimeError("structured delivery recovery pending")
            await asyncio.to_thread(delete_recovery, path)
            recovered += 1
        except Exception as error:
            try:
                await asyncio.to_thread(_reschedule, path, record, error)
            except FileNotFoundError:
                pass
            except OSError as storage_error:
                logger.warning(f"更新回执队列失败 receipt_id={path.stem} error_type={type(storage_error).__name__}")
    return recovered


async def prune_receipts(root: Path, *, now: datetime | None = None, limit: int = 100) -> int:
    """Remove old deduplication markers only when no recovery file remains."""
    if root.is_symlink() or limit <= 0:
        return 0
    cutoff = (now or datetime.now()) - timedelta(days=30)
    async with get_session() as db:
        ids = list((await db.scalars(Select(DeliveryRecoveryReceipt.receipt_id)
                    .where(DeliveryRecoveryReceipt.created_at < cutoff)
                    .order_by(DeliveryRecoveryReceipt.created_at).limit(limit))).all())
        folders = [root, *(root / "archive" / reason for reason in _ARCHIVE_REASONS)]
        removable = [receipt_id for receipt_id in ids if _ID.fullmatch(receipt_id)
                     and not any((folder / (receipt_id + ".json")).exists() for folder in folders)]
        if not removable:
            return 0
        result = await db.execute(delete(DeliveryRecoveryReceipt).where(
            DeliveryRecoveryReceipt.receipt_id.in_(removable), DeliveryRecoveryReceipt.created_at < cutoff))
        await db.commit()
        return cast(CursorResult[Any], result).rowcount
