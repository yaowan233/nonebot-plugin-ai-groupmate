"""Replay acknowledged sends locally. Never depend on live QQ accounts or a live DB."""

import os
import time
import asyncio
from uuid import uuid4
from types import SimpleNamespace
from typing import Any
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select


def _bot(account):
    from nonebot.adapters.onebot.v11 import Bot

    adapter = MagicMock()
    adapter.get_name.return_value = "OneBot V11"
    adapter._call_api = AsyncMock(return_value={"message_id": 123})
    return Bot(adapter, account)


def _record():
    from nonebot_plugin_ai_groupmate.delivery_recovery import HistoryEntry, RecoveryRecord, StructuredDelivery

    group = uuid4().hex
    now = datetime.now()
    return RecoveryRecord(
        receipt_id=uuid4().hex,
        entries=[HistoryEntry(session_id=group, user_id="miyuki", user_name="miyuki", content="id: 123\nhello", created_at=now)],
        structured=StructuredDelivery(platform="OneBot V11", scope="group", session_id=group, platform_id="123",
                                      sender_id="A", sender_name="miyuki", bot_id="A", reply_to_id="122",
                                      parts=[{"type": "text", "text": "hello"}], created_at=now),
    )


async def _echo(record, **overrides):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.structured_message import record_inbound

    fields: dict[str, Any] = {**record.structured.model_dump(), "sender_id": "B", "sender_kind": "bot", "sender_name": "peer"}
    fields.update(overrides)
    async with get_session() as db:
        assert await record_inbound(db, **fields)
        await db.commit()


async def _rows(group):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import ChatHistory, StructuredMessage

    async with get_session() as db:
        snapshots = (await db.scalars(select(StructuredMessage).where(StructuredMessage.session_id == group))).all()
        history = (await db.scalars(select(ChatHistory).where(ChatHistory.session_id == group))).all()
        assert len(snapshots) == len(history) == 1
        return snapshots[0]


async def test_capture_actual_sender_via_nonebot_api_even_when_receipt_keeps_origin(tmp_path, monkeypatch):
    from nonebot.adapters import Bot
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import ChatHistory
    from nonebot_plugin_ai_groupmate.agent.delivery import OutboundIdentity, send_and_finalize

    monkeypatch.setattr(plugin, "plugin_data_dir", tmp_path)
    origin = _bot("A")
    group = uuid4().hex
    identity = OutboundIdentity("OneBot V11", "group", "A", "miyuki")

    async def send(self, **kwargs):
        # The load balancer calls the original API with B. Alconna returns A.
        worker = _bot("B")
        answer = await Bot.call_api(worker, "send_group_msg", group_id=group, message=[])
        return SimpleNamespace(bot=origin, msg_ids=[answer])

    monkeypatch.setattr(UniMessage, "send", send)
    receipt = await send_and_finalize(
        None, group, UniMessage.text("hello"), send_options={}, session_factory=get_session,
        record=lambda mid: [ChatHistory(session_id=group, user_id="bot", user_name="bot", content_type="bot", content="hello")],
        outbound_identity=identity,
    )
    assert receipt.structured_saved
    row = await _rows(group)
    assert (row.sender_id, row.bot_id) == ("B", "B")
    assert identity.bot_id == "A"


async def test_sender_tracking_is_scoped_to_call_group_and_ack():
    from nonebot_plugin_ai_groupmate.agent.delivery import track_group_sends, observe_group_send

    async def simulate(bot_id):
        with track_group_sends("group") as senders:
            await asyncio.sleep(0)
            await observe_group_send(_bot(bot_id), None, "send_msg", {"group_id": "group"}, {"message_id": 42})
            await observe_group_send(_bot("wrong"), RuntimeError(), "send_group_msg", {"group_id": "group"}, {"message_id": 42})
            await observe_group_send(_bot("wrong"), None, "send_msg", {"group_id": "other"}, {"message_id": 42})
            await observe_group_send(_bot("wrong"), None, "send_private_msg", {"group_id": "group"}, {"message_id": 42})
            await observe_group_send(_bot("wrong"), None, "send_msg", {"group_id": "group"}, {})
            await asyncio.sleep(0)
        await observe_group_send(_bot("wrong"), None, "send_msg", {"group_id": "group"}, {"message_id": 42})
        assert senders == {"42": ("OneBot V11", bot_id)}
    await asyncio.gather(simulate("A"), simulate("B"))


async def test_peer_echo_preserves_real_sender_and_media_with_idempotent_replay(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import delivery_recovery as recovery

    monkeypatch.setattr(recovery, "get_bots", lambda: {"A": _bot("A"), "B": _bot("B")})
    root = tmp_path / "journal"
    record = _record()
    assert record.structured
    record.structured.parts.append({"type": "image", "media_id": "7"})
    incoming = [{"type": "text", "text": "hello"}, {"type": "image", "media_id": "7", "source_hash": "peer-hash"}]
    await _echo(record, parts=incoming)
    for _ in range(2):
        path = recovery.write_recovery(root, record)
        assert await recovery.recover_pending(root, tmp_path) == 1
        assert not path.exists()
    row = await _rows(record.structured.session_id)
    assert row.sender_id == "B"
    assert row.sender_name == "peer"
    assert row.parts == incoming
    assert not (root / "archive").exists()


@pytest.mark.parametrize("change", [
    {"sender_kind": "user"}, {"bot_id": "C"}, {"reply_to_id": "different"},
    {"parts": [{"type": "text", "text": "different"}]}, {"sender_id": "A", "parts": [{"type": "text", "text": "different"}]},
])
async def test_never_merge_conflicting_echo(tmp_path, monkeypatch, change):
    from nonebot_plugin_ai_groupmate import delivery_recovery as recovery

    monkeypatch.setattr(recovery, "get_bots", lambda: {"A": _bot("A"), "B": _bot("B")})
    record = _record()
    assert record.structured
    await _echo(record, **change)
    path = recovery.write_recovery(tmp_path, record)
    original = path.read_bytes()
    assert await recovery.recover_pending(tmp_path, tmp_path) == 0
    assert not path.exists()
    assert (tmp_path / "archive" / "conflict" / path.name).read_bytes() == original
    row = await _rows(record.structured.session_id)
    assert row.parts == change.get("parts", record.structured.parts)
    assert await recovery.recover_pending(tmp_path, tmp_path) == 0


async def test_disconnected_peer_waits_for_proof_and_then_recovers(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import delivery_recovery as recovery

    bots = {"A": _bot("A")}
    monkeypatch.setattr(recovery, "get_bots", lambda: bots)
    record = _record()
    assert record.structured
    await _echo(record)
    path = recovery.write_recovery(tmp_path, record)
    assert await recovery.recover_pending(tmp_path, tmp_path) == 0
    assert path.is_file()
    assert path.stat().st_mtime > time.time()
    bots["B"] = _bot("B")
    os.utime(path, (1, 1))
    assert await recovery.recover_pending(tmp_path, tmp_path) == 1
    assert (await _rows(record.structured.session_id)).sender_id == "B"


async def test_transient_failures_back_off_then_archive_without_sending(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import delivery_recovery as recovery

    record = _record()
    path = recovery.write_recovery(tmp_path, record)
    unavailable = AsyncMock(side_effect=OSError("temporary outage"))
    monkeypatch.setattr(recovery, "apply_history", unavailable)
    for n in range(5):
        os.utime(path, (1, 1))
        assert await recovery.recover_pending(tmp_path, tmp_path) == 0
        if n < 4:
            assert path.stat().st_mtime - time.time() == pytest.approx(300 * 2**n, abs=5)
            assert await recovery.recover_pending(tmp_path, tmp_path) == 0
    assert unavailable.await_count == 5
    assert not path.exists()
    archived = tmp_path / "archive" / "exhausted" / path.name
    assert recovery.RecoveryRecord.model_validate_json(archived.read_bytes()).entries == record.entries


async def test_expired_publication_is_skipped_but_next_is_applied(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import delivery_recovery as recovery
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileTaskError

    record = _record()
    assert record.structured
    record.structured.created_at -= timedelta(days=2)
    record.entries[0].created_at -= timedelta(days=2)
    image = recovery.Publication(session_id=record.structured.session_id, user_id="member", bot_id="A",
                                 is_private=False, file_id=uuid4().hex, message_id="123")
    record.publications = [image, image.model_copy(update={"file_id": uuid4().hex})]
    record.structured.parts.append({"type": "image", "file_id": image.file_id})
    incoming = [{"type": "text", "text": "hello"}, {"type": "image", "media_id": "7"}]
    await _echo(record, parts=incoming)
    monkeypatch.setattr(recovery, "get_bots", lambda: {"A": _bot("A"), "B": _bot("B")})
    calls = []

    def publish(root, item):
        calls.append(item.file_id)
        if item == image:
            raise FileTaskError("file_not_found", "gone")

    monkeypatch.setattr(recovery, "apply_publication", publish)
    path = recovery.write_recovery(tmp_path, record)
    assert await recovery.recover_pending(tmp_path, tmp_path) == 1
    assert calls == [item.file_id for item in record.publications]
    assert not path.exists()
    assert (await _rows(record.structured.session_id)).parts == incoming


async def test_malformed_record_leaves_queue_without_blocking_next(tmp_path):
    from nonebot_plugin_ai_groupmate import delivery_recovery as recovery

    broken = tmp_path / (uuid4().hex + ".json")
    broken.write_bytes(b"{")
    recovery.write_recovery(tmp_path, _record())
    assert await recovery.recover_pending(tmp_path, tmp_path) == 1
    assert (tmp_path / "archive" / "invalid" / broken.name).read_bytes() == b"{"
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize(("code", "settled"), [("file_expired", True), ("file_not_found", False)])
async def test_only_permanent_file_loss_is_skipped(tmp_path, monkeypatch, code, settled):
    from nonebot_plugin_ai_groupmate import delivery_recovery as recovery
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileTaskError

    record = _record()
    assert record.structured
    record.publication = recovery.Publication(session_id=record.structured.session_id, user_id="member", bot_id="A",
                                               is_private=False, file_id=uuid4().hex, message_id="123")

    def unavailable(root, item):
        raise FileTaskError(code, "unavailable")

    monkeypatch.setattr(recovery, "apply_publication", unavailable)
    path = recovery.write_recovery(tmp_path, record)
    assert await recovery.recover_pending(tmp_path, tmp_path) == int(settled)
    assert path.exists() != settled
    await _rows(record.structured.session_id)


@pytest.mark.parametrize("mismatch", ["adapter", "private", "media", "no_evidence", "timestamp"])
async def test_other_account_is_not_enough_to_trust_an_echo(tmp_path, monkeypatch, mismatch):
    from nonebot_plugin_ai_groupmate import delivery_recovery as recovery

    record = _record()
    assert record.structured
    bot = _bot("B")
    overrides = {}
    if mismatch == "adapter":
        monkeypatch.setattr(bot.adapter, "get_name", lambda: "different")
    elif mismatch == "private":
        record.structured.scope = "private"
    elif mismatch == "timestamp":
        overrides["created_at"] = record.structured.created_at - timedelta(hours=2)
    elif mismatch == "media":
        overrides["parts"] = [*record.structured.parts, {"type": "image", "media_id": "1"}]
        record.structured.parts.append({"type": "image", "media_id": "2"})
    else:
        record.structured.parts = [{"type": "image"}]
    monkeypatch.setattr(recovery, "get_bots", lambda: {"A": _bot("A"), "B": bot})
    await _echo(record, **overrides)
    path = recovery.write_recovery(tmp_path, record)
    assert await recovery.recover_pending(tmp_path, tmp_path) == 0
    assert (tmp_path / "archive" / "conflict" / path.name).exists()
