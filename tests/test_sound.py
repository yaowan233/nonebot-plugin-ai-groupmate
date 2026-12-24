import json
import asyncio
from types import SimpleNamespace
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from test_file_tools import toolset, workspace

from deploy.sound import service

BRIEF = {"kind": "instrumental", "description": "温暖、缓慢展开的原创纯音乐", "seconds": 8}


async def test_sound_inside_chat_deduplicates_and_sends_only_generated_voice(tmp_path, monkeypatch):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent import sound, file_tools

    data = b"fixture-from-provider"
    provider = AsyncMock(return_value=("ready", data))
    monkeypatch.setattr(sound, "exchange", provider)
    monkeypatch.setattr(sound, "available", lambda: True)
    async with get_session() as db:
        generate, _ = sound.create_sound_tools(db, workspace(tmp_path), None)
        results = await asyncio.gather(generate.ainvoke(BRIEF), generate.ainvoke(BRIEF))
        assert provider.await_count == 1
        result = next(json.loads(item) for item in results if json.loads(item)["ok"])
        file_id = result["data"]["file_id"]
        assert workspace(tmp_path).read(file_id) == data
    delivery = AsyncMock(return_value=SimpleNamespace(message_id="sent", note="", history_saved=True, publication_saved=False))
    monkeypatch.setattr(file_tools, "send_and_finalize", delivery)
    send = toolset(tmp_path)["send_file"]
    uploaded = workspace(tmp_path).save(b"upload", "sound.wav", content_type="audio/wav")
    invalid = await send.ainvoke({"file_id": uploaded.file_id, "as_voice": True})
    assert json.loads(invalid)["reason_code"] == "invalid_voice"
    assert not json.loads(await send.ainvoke({"file_id": file_id, "text": "配文", "as_voice": True}))["ok"]
    receipt = json.loads(await send.ainvoke({"file_id": file_id, "as_voice": True}))
    assert receipt["delivery_state"] == "completed"
    assert delivery.await_count == 1
    assert delivery.await_args
    assert delivery.await_args.args[2][0].type == "voice"
    assert delivery.await_args.args[2][0].raw == data


async def test_check_does_not_submit_and_tickets_are_isolated(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import sound

    channel = AsyncMock(return_value=("missing", b""))
    monkeypatch.setattr(sound, "exchange", channel)
    for changes in ({}, {"user_id": "b"}, {"session_id": "elsewhere"}, {"is_private": True}, {"bot_id": "b"}):
        _, get_sound = sound.create_sound_tools(AsyncMock(), workspace(tmp_path, **changes), None)
        data = json.loads(await get_sound.ainvoke({"ticket": "a" * 32}))
        assert not data["ok"]
    assert len({c.args[0] for c in channel.await_args_list}) == 5
    assert all(c.args[1] is None for c in channel.await_args_list)


async def test_sound_unavailable_no_synthetic_fallback_or_leaking_production_notes(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import sound, hobbies
    from nonebot_plugin_ai_groupmate.scheduled_tasks import utcnow

    monkeypatch.setattr(sound, "available", lambda: False)
    task = hobbies.HobbyInput.model_validate({"work_format": "sound", "work": json.dumps(BRIEF), "show": "想给大家听"})
    assert hobbies.revise(None, task, utcnow()) is None
    assert "description" not in sound.project_guide()
    monkeypatch.setattr(sound, "available", lambda: True)
    assert "instrumental" in sound.project_guide()
    project = hobbies.revise(None, task, utcnow())
    assert project
    assert not hobbies.revise(project, hobbies.HobbyInput.model_validate({"excerpt": "description"}), utcnow())
    channel = AsyncMock(return_value=("pending", b""))
    monkeypatch.setattr(sound, "exchange", channel)
    edition = project["editions"][0]
    assert not await sound.project_audio("bot", "", edition, submit=True)
    assert not await sound.project_audio("bot", "", edition)
    assert not await sound.project_audio("bot", "group", edition)
    assert channel.await_args_list[0].args[0] == channel.await_args_list[1].args[0]
    assert channel.await_args_list[2].args[0] != channel.await_args_list[0].args[0]
    assert channel.await_args_list[1].args[1] is None


@pytest.mark.parametrize("bad", [{"seconds": 31}, {"seconds": True}, {"kind": "speech"}, {"tool": "arbitrary"}, {"description": "a\nb"}])
def test_no_transport_for_invalid_requests(bad):
    from nonebot_plugin_ai_groupmate.agent.sound import Brief

    with pytest.raises(ValueError, match="bad brief"):
        service.validate({**BRIEF, **bad})
    with pytest.raises(ValueError, match="validation error"):
        Brief(**{**BRIEF, **bad})


async def test_worker_dedup_and_quota(monkeypatch, tmp_path):
    monkeypatch.setattr(service, "CACHE", tmp_path)
    monkeypatch.setattr(service, "MAX_DAILY", 8)
    queue = asyncio.Queue(2)
    monkeypatch.setattr(service, "queue", queue)

    async def request(key, brief=BRIEF):
        reader = asyncio.StreamReader()
        reader.feed_data(json.dumps({"key": key * 64, "brief": brief}).encode() + b"\n")
        output = bytearray()
        writer = SimpleNamespace(write=output.extend, drain=AsyncMock(), close=lambda: None)
        await service.handle(reader, writer)
        return json.loads(output)["status"]

    assert await request("a") == await request("a") == "pending"
    assert await request("a", None) == "pending"
    assert await request("b") == "limit"
    assert await request("c", None) == "missing"
    assert queue.qsize() == 1
    path, job, _ = await queue.get()
    service.save(path, {**job, "status": "unknown"})
    assert await request("a") == "unknown"
    assert queue.empty()
    assert "description" not in path.read_text()


async def test_pending_sound_polls_same_id_and_stops_on_block(tmp_path, monkeypatch):
    rpc = AsyncMock(side_effect=[
        {"structuredContent": {"status": "pending", "task_id": "private-job", "retry_after_seconds": 7}},
        {"structuredContent": {"status": "blocked"}},
    ])

    @asynccontextmanager
    async def session():
        yield rpc

    monkeypatch.setattr(service, "session", session)
    pause = AsyncMock()
    monkeypatch.setattr(service.asyncio, "sleep", pause)
    assert await service.generate(BRIEF, tmp_path / "request.json") == "blocked"
    pause.assert_awaited_once_with(7)
    assert rpc.await_count == 2
    assert rpc.await_args_list[0].args[0] == "sound.generate_audio"
    assert rpc.await_args_list[1].args == ("sound.get_audio_result", {"task_id": "private-job"})


def test_download_rejects_non_sound_links_before_connect(tmp_path):
    with pytest.raises(ValueError, match="invalid Sound resource"):
        service.download({"size": 16, "_meta": {"openai/downloadUrl": "https://example.invalid/data"},
                          "type": "resource_link", "uri": "sediment://file"}, tmp_path / "a.wav")
    assert not list(tmp_path.iterdir())
