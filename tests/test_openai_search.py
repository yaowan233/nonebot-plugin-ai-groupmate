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
        return httpx.Response(payload.get("code", 200), json=payload)

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    return requests, payload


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


async def test_autonomous_paths_use_selected_key_and_only_public_query(remote, monkeypatch):
    from nonebot_plugin_ai_groupmate import agent, plugin_config
    from nonebot_plugin_ai_groupmate.agent import discovery, common_tools, public_discovery

    monkeypatch.setattr(plugin_config, "initiative_discovery_web_enabled", True)
    monkeypatch.setattr(plugin_config, "proactive_observation_enabled", True)
    monkeypatch.setattr(plugin_config, "web_search_provider", "openai")
    monkeypatch.setattr(plugin_config, "openai_search_api_key", "dedicated")
    monkeypatch.setattr(
        agent, "search_web", common_tools.create_search_web_tool(None, provider="openai", openai_api_key="dedicated")
    )
    assert discovery._web_enabled()
    assert public_discovery._enabled()
    pages = await public_discovery._search("光谱")
    assert pages
    assert pages[0]["title"] == "原始来源"
    assert "__public__" not in remote[0][0].content.decode()
    monkeypatch.setattr(plugin_config, "openai_search_api_key", "")
    assert not discovery._web_enabled()
    assert not public_discovery._enabled()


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
