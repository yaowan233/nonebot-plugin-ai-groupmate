"""Offline replays of the chat and independent reader image pipelines."""
import asyncio
import json
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from test_image_generation import png
from test_exploration_topics import LINKED, REST, saved


def hits(prefix="a", count=5):
    return [
        {"url": f"https://photos.example/{prefix}{i}.png", "description": f"候选 {i}",
         "source_url": f"https://gallery.example/page/{prefix}{i}"}
        for i in range(1, count + 1)
    ]


def transport(monkeypatch, respond):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("8.8.8.8", 443))])
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))


def chat(monkeypatch, **options):
    from nonebot_plugin_ai_groupmate.agent import image_search_tools as tools

    async def find(query, **kwargs):
        return "openai", hits(query)

    monkeypatch.setattr(tools, "lookup_web_images", find)
    return tools.create_web_image_tools(
        SimpleNamespace(commit=AsyncMock(), add=lambda row: None), "room", None, bot_name="bot",
        supports_images=True, openai_api_key="offline", tavily_api_key="", **options,
    )


async def test_chat_falls_through_to_actual_id_and_caches_for_send(monkeypatch):
    from nonebot_plugin_alconna import UniMessage
    from nonebot_plugin_ai_groupmate.image_preparation import prepare_image

    gets = []
    def respond(req):
        gets.append(req.url.path)
        assert req.url.host == "8.8.8.8" and req.headers["host"] == "photos.example"
        if req.url.path == "/a1.png":
            raise httpx.ConnectError("connection refused")
        if req.url.path == "/a2.png":
            return httpx.Response(403)
        if req.url.path == "/a3.png":
            return httpx.Response(200, content=b"not an image")
        if req.url.path == "/a4.png":
            raise httpx.ReadTimeout("stalled")
        return httpx.Response(200, content=png("red"))

    transport(monkeypatch, respond)
    search, send, preview = chat(monkeypatch)
    await search.ainvoke({"query": "a"})
    await search.ainvoke({"query": "b"})
    output = await preview.ainvoke({"image_ids": ["web-image-1"]})
    assert sorted(gets) == [f"/a{i}.png" for i in range(1, 6)]
    results = json.loads(output[0]["text"])["data"]["images"]
    assert {i["image_id"]: i["status"] for i in results} == {
        "web-image-1": "description_only", "web-image-5": "preview_provided",
    }
    assert "web-image-5" in output[-2]["text"]
    assert output[-1]["image_url"]["url"] == prepare_image(png("red")).data_uri
    sent = AsyncMock(return_value=SimpleNamespace(msg_ids=[{"message_id": 9}]))
    monkeypatch.setattr(UniMessage, "send", sent)
    assert json.loads(await send.ainvoke({"image_id": "web-image-1"}))["reason_code"] == "unverified_image"
    sent.assert_not_awaited()
    await preview.ainvoke({"image_ids": ["web-image-5"]})
    sent_result = json.loads(await send.ainvoke({"image_id": "web-image-5"}))
    assert sent_result["data"]["source_url"] == "https://gallery.example/page/a5"
    assert len(gets) == 5 and sent.await_count == 1


async def test_parallel_downloads_keep_model_order_and_stop_spares(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import image_search_tools as tools

    started = asyncio.Event()
    finished = []
    async def load(url):
        if url.endswith("a4.png"):
            await asyncio.wait_for(started.wait(), 0.5)
        else:
            started.set()
        finished.append(url)
        return "data:image/png;base64,Ynl0ZXM="

    monkeypatch.setattr(tools, "_download_preview", load)
    search, _, preview = chat(monkeypatch)
    await search.ainvoke({"query": "a"})
    output = await preview.ainvoke({"image_ids": ["web-image-4", "web-image-3"]})
    assert [url[-6:] for url in finished] == ["a3.png", "a4.png"]
    assert [i["image_id"] for i in json.loads(output[0]["text"])["data"]["images"]] == ["web-image-4", "web-image-3"]
    assert len([i for i in output if i["type"] == "image_url"]) == 2


async def test_unavailable_batch_is_bounded_and_never_crosses_queries(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import image_search_tools as tools

    load = AsyncMock(side_effect=TimeoutError("not for the model"))
    monkeypatch.setattr(tools, "_download_preview", load)
    search, _, preview = chat(monkeypatch)
    for q in ("a", "b"):
        await search.ainvoke({"query": q})
    output = await preview.ainvoke({"image_ids": ["web-image-4"]})
    assert "not for the model" not in output
    assert json.loads(output)["data"]["images"][0]["status"] == "description_only"
    assert [c.args[0] for c in load.await_args_list] == [hits()[i]["url"] for i in (3, 0, 1, 2, 4)]


async def test_mixed_comparison_shares_download_limit(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import image_search_tools as tools

    load = AsyncMock(side_effect=TimeoutError())
    monkeypatch.setattr(tools, "_download_preview", load)
    search, _, preview = chat(monkeypatch)
    for q in ("a", "b"):
        await search.ainvoke({"query": q})
    await preview.ainvoke({"image_ids": ["web-image-2", "web-image-8"]})
    assert load.await_count == 5
    assert {call.args[0] for call in load.await_args_list[:2]} == {hits()[1]["url"], hits("b")[2]["url"]}


async def test_reference_is_compared_to_real_replacement_and_cannot_cross_batches(monkeypatch, tmp_path):
    from nonebot_plugin_ai_groupmate.agent import image_search_tools as tools

    ref = "data:image/png;base64,dGVzdA=="
    picture = "data:image/png;base64,Ynl0ZXM="
    monkeypatch.setattr(tools, "_reference_image", AsyncMock(return_value=ref))
    async def load(url):
        if url.endswith("a4.png"):
            raise OSError
        return picture

    monkeypatch.setattr(tools, "_download_preview", load)
    search, _, preview = chat(monkeypatch, pic_dir=tmp_path, replied_message_id="123")
    await search.ainvoke({"query": "a", "reference_message_id": "replied"})
    await search.ainvoke({"query": "b"})
    result = await preview.ainvoke({"image_ids": ["web-image-4", "web-image-8"]})
    statuses = {i["image_id"]: i["status"] for i in json.loads(result[0]["text"])["data"]["images"]}
    assert statuses == {"web-image-4": "description_only", "web-image-8": "preview_provided",
                        "web-image-1": "preview_provided"}
    assert [r["image_url"]["url"] for r in result if r["type"] == "image_url"].count(ref) == 1
    ref_label, = [r["text"] for r in result if r["type"] == "text" and "的参考图" in r["text"]]
    assert "web-image-1" in ref_label and "web-image-4" not in ref_label and "web-image-8" not in ref_label


async def test_prefetch_cancels_unused_work(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import image_search_tools as tools

    spare_started, spare_stopped = asyncio.Event(), asyncio.Event()
    async def download(url):
        if url.endswith("a1.png"):
            await spare_started.wait()
            return "data:image/png;base64,Ynl0ZXM="
        spare_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            spare_stopped.set()

    monkeypatch.setattr(tools, "_download_preview", download)
    search, _, preview = chat(monkeypatch)
    await search.ainvoke({"query": "a"})
    await asyncio.wait_for(preview.ainvoke({"image_ids": ["web-image-1"]}), 1)
    assert spare_stopped.is_set()


async def test_reader_stops_before_vision_when_room_becomes_unavailable(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    diary = Diary(tmp_path, "reader")
    await saved(diary, 100)
    enabled = True
    async def fetch(url):
        nonlocal enabled
        enabled = False
        return Download(png("blue"), url, "photo.png", "image/png")

    choose = AsyncMock(side_effect=[
        {"action": "search", "medium": "image", "queries": [LINKED]},
        {"action": "read", "item": 1}, REST,
    ])
    vision = AsyncMock(return_value="星轨在山腰断开")
    await explore(diary, now=100, choose=choose, search=AsyncMock(), search_images=AsyncMock(return_value=hits()),
                  fetch=fetch, perceive=vision, room_allowed=lambda _: enabled)
    vision.assert_not_awaited()
    book = await diary.read()
    assert not book.media_attempts and not book.notes and not book.lease


async def test_download_deadline_keeps_a_ready_spare_and_cancels_stalled_primary(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import image_downloads, image_search_tools as tools

    cancelled = asyncio.Event()
    async def load(url):
        if url.endswith("a1.png"):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return "data:image/png;base64,Ynl0ZXM="

    monkeypatch.setattr(image_downloads, "BATCH_SECONDS", 0.1)
    monkeypatch.setattr(tools, "_download_preview", load)
    search, _, preview = chat(monkeypatch)
    await search.ainvoke({"query": "a"})
    result = await asyncio.wait_for(preview.ainvoke({"image_ids": ["web-image-1"]}), 1)
    assert cancelled.is_set() and "web-image-2" in result[-2]["text"]


async def test_download_log_omits_secrets_and_reports_http_connect_and_decode(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import image_downloads, image_search_tools as tools
    from nonebot_plugin_ai_groupmate.agent.web_fetch import image_transfer

    logs = []
    monkeypatch.setattr(image_downloads, "logger", SimpleNamespace(info=logs.append))
    urls = [f"https://photos.example/private-path/{i}?s=confidential" for i in range(4)]
    def respond(req):
        assert req.extensions["timeout"]["connect"] == 4
        assert req.extensions["timeout"]["read"] == 7
        if req.url.path.endswith("0"):
            raise httpx.ConnectError("confidential")
        if req.url.path.endswith("1"):
            return httpx.Response(403)
        if req.url.path.endswith("2"):
            return httpx.Response(200, content=b"broken")
        return httpx.Response(200, content=png("navy"))

    transport(monkeypatch, respond)
    result = await image_downloads.ranked_images(urls, tools._download_preview,
                                                 active=AsyncMock(return_value=True), source="chat", count=2)
    assert list(result) == [urls[3]]
    assert len(logs) == 4 and all("host=photos.example" in row and "elapsed_ms=" in row for row in logs)
    assert not any(x in str(logs) for x in ("private-path", "confidential", "https:", "data:image"))
    assert any("stage=connect" in row and "ConnectError" in row for row in logs)
    assert any("stage=headers http=403" in row for row in logs)
    assert any("stage=decode http=200" in row and "result=ok" not in row for row in logs)
    assert image_transfer.get() is None


async def test_reader_respects_preferred_alternative_and_inspects_only_the_winner(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    diary = Diary(tmp_path, "observer")
    await saved(diary, 100)
    queries = AsyncMock(return_value=hits())
    choose = AsyncMock(side_effect=[
        {"action": "search", "medium": "image", "queries": [LINKED]},
        {"action": "read", "item": 3, "alternatives": [5, 1]},
        {"action": "save", "interest": "色彩", "detail": "星轨在山腰断开", "reaction": "喜欢留白"}, REST,
    ])
    calls = []
    second = asyncio.Event()
    async def fetch(url):
        calls.append(url)
        if url.endswith("3.png"):
            await asyncio.wait_for(second.wait(), 0.5)
            raise TimeoutError
        second.set()
        return Download(png("navy"), url, "photo.png", "image/png")

    vision = AsyncMock(return_value="星轨在山腰断开")
    await explore(diary, now=100, choose=choose, search=AsyncMock(), search_images=queries,
                  fetch=fetch, perceive=vision, room_allowed=lambda _: True)
    # A spare can start while the second image is still decoding.
    assert [url[-6:] for url in calls] in (["a3.png", "a5.png"], ["a3.png", "a5.png", "a1.png"])
    assert vision.await_count == queries.await_count == 1
    book = await diary.read()
    assert book.media_attempts == 1 and book.notes[0].url == hits()[4]["source_url"]
    assert "data:image" not in book.model_dump_json() + str(choose.await_args_list)


@pytest.mark.parametrize("failure", ["network", "decode", "vision"])
async def test_failed_reader_has_no_evidence_or_daily_charge(tmp_path, failure):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    diary = Diary(tmp_path, "reader")
    await saved(diary, 100)
    choose = AsyncMock(side_effect=[
        {"action": "search", "medium": "image", "queries": [LINKED]},
        {"action": "read", "item": 1}, {"action": "read", "item": 2}, REST,
    ])
    async def load(url):
        if failure == "network":
            raise ConnectionError("do not expose")
        return Download(b"broken" if failure == "decode" else png("blue"), url, "x", "image/png")

    fetch = AsyncMock(side_effect=load)
    vision = AsyncMock(return_value="UNKNOWN")
    await explore(diary, now=100, choose=choose, search=AsyncMock(), search_images=AsyncMock(return_value=hits()),
                  fetch=fetch, perceive=vision, daily_media=1, room_allowed=lambda _: True)
    book = await diary.read()
    assert not book.notes and not book.media_attempts
    assert not any(row.action == "inspect" for row in book.history)
    assert "do not expose" not in book.model_dump_json()
    if failure == "vision":
        assert vision.await_count == 1
    else:
        assert fetch.await_count == 5 and not vision.await_count
