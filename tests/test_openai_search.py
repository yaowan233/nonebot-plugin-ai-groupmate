"""Only fixed, offline Responses API fixtures. No live requests."""

import json

import httpx
import pytest
from test_common_tools import _invoke_search


@pytest.fixture
def remote(monkeypatch):
    requests = []
    payload = {
        "status": "completed",
        "output": [
            {"type": "web_search_call", "status": "completed"},
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": "简短发现[1]别的说法[2]",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://docs.example.org/a",
                                "title": "原始来源",
                                "start_index": 4,
                                "end_index": 7,
                            },
                            {
                                "type": "url_citation",
                                "url": "https://example.org.evil.org/b",
                                "title": "别处",
                                "start_index": 11,
                                "end_index": 14,
                            },
                        ],
                    }
                ],
            },
        ],
    }

    def respond(request):
        requests.append(request)
        if request.method == "GET":
            from test_image_generation import png
            return httpx.Response(200, content=png("navy"), headers={"content-type": "image/png"})
        return httpx.Response(payload.get("code", 200), json=payload)

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    return requests, payload


async def test_agent_image_search_returns_only_real_images_with_independent_sources(remote):
    from nonebot_plugin_ai_groupmate.agent.image_search_tools import create_web_image_tools

    requests, payload = remote
    actual = {
        "type": "image_result", "image_url": "https://img.example.org/photo.jpg",
        "source_website_url": "https://example.org/album", "caption": "云层下的山",
        "image_width": 1440, "image_height": 726,
    }
    payload["output"][0]["results"] = [
        {"type": "text_result", "url": "https://example.org/story"},
        {**actual, "image_url": "http://127.0.0.1/private"},
        actual, actual,
    ]
    search, *_ = create_web_image_tools(None, "private-session", None, tavily_api_key="", bot_name="bot",
                                        openai_api_key="image-key", openai_model="gpt-6.3-astra")
    result = json.loads(await search.ainvoke({"query": "有低云的山景"}))
    assert result["data"]["provider"] == "openai"
    assert result["data"]["images"] == [{
        "image_id": "web-image-1", "url": "https://img.example.org/photo.jpg",
        "source_url": "https://example.org/album", "description": "云层下的山",
        "width": 1440, "height": 726,
    }]
    body = json.loads(requests[0].content)
    assert body["store"] is False and body["max_tool_calls"] == 1
    assert body["include"] == ["web_search_call.results"]
    assert "image" in body["tools"][0]["search_content_types"]
    assert "private-session" not in str(body)


async def test_image_candidates_fit_the_agent_context_without_splitting_links(remote):
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits
    from nonebot_plugin_ai_groupmate.agent.image_search_tools import create_web_image_tools

    _, payload = remote
    hits = [{"type": "image_result", "image_url": f"https://gallery.example.org/{i}/" + "a" * 650 + ".jpg",
             "source_website_url": f"https://gallery.example.org/pages/{i}/" + "b" * 640,
             "caption": "长图说明" * 120} for i in range(5)]
    payload["output"][0]["results"] = hits
    search, *_ = create_web_image_tools(None, "room", None, bot_name="bot", openai_api_key="primary", tavily_api_key="")
    result = await search.ainvoke({"query": "版画"})
    assert len(result) <= AgentRunLimits().tool_result_max_chars
    candidates = json.loads(result)["data"]["images"]
    assert len(candidates) >= 2
    for item, hit in zip(candidates, hits):
        assert item["url"] == hit["image_url"] and item["source_url"] == hit["source_website_url"]


@pytest.mark.parametrize("status", [200, 429, 503])
async def test_image_query_uses_tavily_only_when_gpt_has_no_usable_images(remote, monkeypatch, status):
    from unittest.mock import AsyncMock
    from nonebot_plugin_ai_groupmate.agent import image_search_tools as tools

    requests, payload = remote
    fallback = AsyncMock()
    fallback.ainvoke.return_value = {"images": ["https://gallery.example.org/b.png"]}
    monkeypatch.setattr(tools, "TavilySearch", lambda **_: fallback)
    search, *_ = tools.create_web_image_tools(None, "group", None, tavily_api_key="backup", bot_name="bot",
                                              openai_api_key="primary")
    payload["output"][0]["results"] = [{"type": "image_result", "image_url": "https://gallery.example.org/a.png"}]
    first = json.loads(await search.ainvoke({"query": "版画"}))
    assert first["data"]["provider"] == "openai"
    fallback.ainvoke.assert_not_awaited()
    payload["code"] = status
    payload["output"][0]["results"] = [{"type": "image_result", "image_url": "data:image/png;base64,AA"}]
    second = json.loads(await search.ainvoke({"query": "夜景版画"}))
    assert len(requests) == 2
    assert second["data"]["provider"] == "tavily"
    assert second["data"]["images"][0]["image_id"] == "web-image-2"
    fallback.ainvoke.assert_awaited_once_with({"query": "夜景版画"})


@pytest.mark.parametrize("refusal", ["message", "filter", "blocked"])
async def test_refused_image_request_never_reaches_another_provider(remote, monkeypatch, refusal):
    from nonebot_plugin_ai_groupmate.agent import image_search_tools as tools

    _, payload = remote
    if refusal == "message":
        payload["output"] = [{"type": "message", "content": [{"type": "refusal", "refusal": "refused"}]}]
    elif refusal == "filter":
        payload.update(status="incomplete", incomplete_details={"reason": "content_filter"})
    else:
        payload.update(code=400, error={"type": "invalid_request_error", "message": "Request blocked"})
    monkeypatch.setattr(tools, "TavilySearch", lambda **_: pytest.fail("must not relay a refusal"))
    search, *_ = tools.create_web_image_tools(None, "group", None, tavily_api_key="backup", bot_name="bot",
                                              openai_api_key="primary")
    result = json.loads(await search.ainvoke({"query": "受限请求"}))
    assert result["reason_code"] == "image_search_refused" and not result["retryable"]


async def test_similar_search_uses_selected_quoted_image_without_sending_chat_or_private_metadata(remote, tmp_path, monkeypatch):
    import socket
    from uuid import uuid4
    from test_image_generation import png
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_ai_groupmate.model import MediaStorage
    from nonebot_plugin_ai_groupmate.structured_message import record_inbound
    from nonebot_plugin_ai_groupmate.image_preparation import prepare_image
    from nonebot_plugin_ai_groupmate.agent.image_search_tools import create_web_image_tools

    requests, payload = remote
    payload["output"][0]["results"] = [{"type": "image_result", "image_url": "https://gallery.example.org/match.jpg"}]
    room = f"art-room-{uuid4()}"
    async with get_session() as db:
        parts = [{"type": "text", "text": "unrelated-private-text"}]
        for color in ("blue", "red"):
            (tmp_path / f"{color}.png").write_bytes(png(color))
            media = MediaStorage(file_hash=str(uuid4()), file_path=f"{color}.png", description="")
            db.add(media)
            await db.flush()
            parts.append({"type": "image", "media_id": str(media.media_id)})
        await record_inbound(db, platform="qq", scope="group", session_id=room, platform_id="quoted-post",
                             sender_id="private-sender", sender_name="sender", reply_to_id=None, parts=parts)
        await db.commit()
        def tools(private):
            return create_web_image_tools(db, room, None, tavily_api_key="", openai_api_key="key",
                bot_name="bot", pic_dir=tmp_path, replied_message_id="quoted-post", platform="qq",
                is_private=private, supports_images=True)

        args = {"query": "相似构图的照片", "reference_message_id": "replied", "reference_image_index": 2}
        denied = json.loads(await tools(True)[0].ainvoke(args))
        assert not denied["ok"] and not requests
        search, _, preview = tools(False)
        result = json.loads(await search.ainvoke(args))
        assert result["data"]["mode"] == "similar"
        body = json.loads(requests[0].content)
        assert all(secret not in str(body) for secret in (room, "quoted-post", "private-sender", "unrelated-private-text"))
        parts_sent = body["input"][0]["content"]
        assert [part["image_url"] for part in parts_sent if part["type"] == "input_image"] == [prepare_image(png("red")).data_uri]
        assert "data:image" not in str(result)
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("8.8.8.8", 443))])
        compared = await preview.ainvoke({"image_ids": [result["data"]["images"][0]["image_id"]]})
        assert [b["image_url"]["url"] for b in compared if b["type"] == "image_url"] == [
            prepare_image(png("red")).data_uri, prepare_image(png("navy")).data_uri,
        ]
        assert requests[-1].url.host == "8.8.8.8" and requests[-1].headers["host"] == "gallery.example.org"


async def test_query_uses_only_annotated_sources_and_public_filters(remote):
    from nonebot_plugin_ai_groupmate.agent import common_tools

    requests, _ = remote
    client = common_tools.create_search_web_tool(None, provider="openai", openai_api_key="demo-key")
    output = await _invoke_search(
        client, common_tools, query="光谱", include_domains=["Example.org"], start_date="2026-10-01"
    )
    (request,) = requests
    assert str(request.url) == "https://api.openai.com/v1/responses"
    assert request.headers["authorization"] == "Bearer demo-key"
    body = json.loads(request.content)
    assert body["store"] is False
    assert body["tool_choice"] == "required"
    assert body["model"] == "gpt-6.3-astra"
    assert body["tools"][0]["type"] == "web_search"
    assert body["tools"][0]["filters"]["allowed_domains"] == ["example.org"]
    assert "2026-10-01" in body["input"]
    assert "光谱" in body["input"]
    assert output["data"]["provider"] == "openai"
    (row,) = output["data"]["results"]
    assert "简短发现" in row["content"]
    assert "别的说法" not in row["content"]
    assert row["url"] == "https://docs.example.org/a"


async def test_search_never_falls_back_or_accepts_uncited_text(remote):
    from nonebot_plugin_ai_groupmate.agent import common_tools

    requests, payload = remote
    missing = common_tools.create_search_web_tool("tavily", provider="openai", deepseek_api_key="deepseek")
    result = await _invoke_search(missing, common_tools)
    assert not requests
    assert result["reason_code"] == "not_configured"
    client = common_tools.create_search_web_tool(None, provider="openai", openai_api_key="demo-key")
    payload["output"].pop(0)
    result = await _invoke_search(client, common_tools)
    assert not result["ok"]
    payload["code"] = 401
    result = await _invoke_search(client, common_tools)
    assert result["reason_code"] == "authentication_failed"
    assert "demo-key" not in str(result)
    assert "OpenAI" in str(result)


async def test_default_real_config_uses_astra_and_the_responses_search_tool(remote, monkeypatch):
    from nonebot_plugin_ai_groupmate import agent, plugin_config
    from nonebot_plugin_ai_groupmate.agent import common_tools
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.runtime_config import SECRET_FIELDS

    default = ScopedConfig()
    assert default.web_search_provider == "openai"
    assert default.openai_search_model == "gpt-6.3-astra"
    assert "openai_search_api_key" in SECRET_FIELDS
    monkeypatch.setattr(plugin_config, "web_search_provider", default.web_search_provider)
    monkeypatch.setattr(plugin_config, "openai_search_api_key", "dedicated")
    monkeypatch.setattr(plugin_config, "openai_search_model", default.openai_search_model)
    monkeypatch.setattr(agent, "search_web", agent.search_web)
    agent.refresh_runtime_resources()
    await _invoke_search(agent.search_web, common_tools, query="来源")
    body = json.loads(remote[0][0].content)
    assert body["model"] == "gpt-6.3-astra"
    assert body["tools"] == [{"type": "web_search"}]
