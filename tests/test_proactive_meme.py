from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage


def test_unaddressed_message_does_not_sample_proactive_meme(monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin.plugin_config, "reply_probability", 0.01)
    monkeypatch.setattr(plugin.plugin_config, "proactive_reaction_probability", 0.05)
    monkeypatch.setattr(plugin.plugin_config, "proactive_meme_probability", 0.02)
    rolls = iter([0.5])
    monkeypatch.setattr(plugin.random, "random", lambda: next(rolls))

    result = plugin._sample_proactive_reply_modes(
        addressed=False,
        continuous=False,
        command_like=False,
        has_text=True,
        is_group=True,
        reaction_supported=True,
        reply_probability=0.01,
    )

    assert result == (False, False, False)


def test_addressed_message_never_uses_proactive_sampling(monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(
        plugin.random,
        "random",
        lambda: (_ for _ in ()).throw(AssertionError("不应进行随机采样")),
    )

    result = plugin._sample_proactive_reply_modes(
        addressed=True,
        continuous=False,
        command_like=False,
        has_text=True,
        is_group=True,
        reaction_supported=True,
        reply_probability=0.01,
    )

    assert result == (False, False, False)


def test_group_reply_probability_controls_proactive_sampling(monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin.random, "random", lambda: 0.075)

    result = plugin._sample_proactive_reply_modes(
        addressed=False,
        continuous=False,
        command_like=False,
        has_text=True,
        is_group=True,
        reaction_supported=True,
        reply_probability=0.08,
    )

    assert result == (True, False, False)


@pytest.mark.asyncio
async def test_proactive_meme_gatekeeper_uses_a_casual_reaction_boundary(monkeypatch):
    from nonebot_plugin_ai_groupmate import agent

    captured_messages = []

    class FakeFlashModel:
        async def ainvoke(self, messages):
            captured_messages.extend(messages)
            return AIMessage(content="YES")

    monkeypatch.setattr(agent, "get_gatekeeper_model", lambda: FakeFlashModel())

    result = await agent.check_if_should_reply(
        "Alice: 今天又加班",
        "想用表情包自然吐槽",
        "bot",
        proactive_meme_only=True,
    )

    assert result is True
    assert "低概率主动表情包采样" in captured_messages[0].content
    assert "敏感或沉重话题" in captured_messages[0].content


@pytest.mark.asyncio
async def test_proactive_meme_graph_only_exposes_meme_actions(monkeypatch):
    from nonebot_plugin_ai_groupmate import agent

    captured_base_tools: list[str] = []
    captured_search_options: dict[str, Any] = {}
    flash_model = object()
    flash_factory_calls = 0

    class FakeSession:
        async def commit(self):
            return None

    async def empty_context(*args: Any, **kwargs: Any) -> str:
        return ""

    async def no_extensions(*args: Any, **kwargs: Any):
        return [], [], []

    def fake_build_chat_graph(model, tools, system_prompt, **kwargs):
        captured_base_tools.extend(tool.name for tool in kwargs["base_tools"])
        return object()

    original_create_search_meme_tool = agent.create_search_meme_tool

    def capture_search_options(*args: Any, **kwargs: Any):
        captured_search_options.update(kwargs)
        return original_create_search_meme_tool(*args, **kwargs)

    monkeypatch.setattr(agent, "get_user_relation_context", empty_context)
    monkeypatch.setattr(agent, "get_group_context", empty_context)
    monkeypatch.setattr(agent, "get_recent_relations_context", empty_context)
    monkeypatch.setattr(agent, "build_registered_agent_extensions", no_extensions)
    monkeypatch.setattr(agent, "get_chat_model", lambda: object())
    def flash_model_factory():
        nonlocal flash_factory_calls
        flash_factory_calls += 1
        return flash_model

    monkeypatch.setattr(agent, "get_flash_model", flash_model_factory)
    monkeypatch.setattr(agent, "build_chat_graph", fake_build_chat_graph)
    monkeypatch.setattr(agent, "create_search_meme_tool", capture_search_options)

    await agent.create_chat_graph(
        FakeSession(),
        "group-1",
        None,
        "user-1",
        "Alice",
        history=[],
        is_private=False,
        proactive_meme_only=True,
    )

    assert captured_base_tools == [
        "search_meme_image",
        "send_meme_image",
        "finish",
    ]
    assert captured_search_options["allow_context_fallback"] is True
    assert captured_search_options["model_factory"] is flash_model_factory
    assert "model" not in captured_search_options
    assert flash_factory_calls == 0


@pytest.mark.asyncio
async def test_private_effective_text_mode_exposes_meme_tools_without_similar(
    monkeypatch,
):
    from nonebot_plugin_ai_groupmate import agent

    captured_base_tools: list[str] = []
    captured_skills: dict[str, list[str]] = {}

    class FakeSession:
        async def commit(self):
            return None

    async def empty_context(*args: Any, **kwargs: Any) -> str:
        return ""

    async def no_extensions(*args: Any, **kwargs: Any):
        return [], [], []

    class DummyTool:
        def __init__(self, name: str):
            self.name = name

    def fake_build_chat_graph(model, tools, system_prompt, **kwargs):
        captured_base_tools.extend(tool.name for tool in kwargs["base_tools"])
        captured_skills.update(
            {
                skill: [tool.name for tool in skill_tools]
                for skill, skill_tools in kwargs["tools_by_skill"].items()
            }
        )
        return object()

    monkeypatch.setattr(agent, "get_user_relation_context", empty_context)
    monkeypatch.setattr(agent, "get_group_context", empty_context)
    monkeypatch.setattr(agent, "get_recent_relations_context", empty_context)
    monkeypatch.setattr(agent, "build_registered_agent_extensions", no_extensions)
    monkeypatch.setattr(agent, "get_chat_model", lambda: object())
    monkeypatch.setattr(agent, "get_flash_model", lambda: object())
    monkeypatch.setattr(agent, "build_chat_graph", fake_build_chat_graph)
    monkeypatch.setattr(
        agent, "create_search_meme_tool", lambda *a, **k: DummyTool("search_meme_image")
    )
    monkeypatch.setattr(
        agent, "create_similar_meme_tool", lambda *a, **k: DummyTool("search_similar_meme_by_id")
    )
    monkeypatch.setattr(
        agent, "create_send_meme_tool", lambda *a, **k: DummyTool("send_meme_image")
    )
    monkeypatch.setattr(
        agent, "create_reply_tool", lambda *a, **k: DummyTool("reply_user")
    )
    monkeypatch.setattr(
        agent, "create_relation_tool", lambda *a, **k: DummyTool("relation_tool")
    )
    monkeypatch.setattr(
        agent, "create_chat_stats_tool", lambda *a, **k: DummyTool("get_chat_stats")
    )
    monkeypatch.setattr(
        agent, "create_mute_tool", lambda *a, **k: DummyTool("mute_user")
    )
    monkeypatch.setattr(
        agent, "create_schedule_message_tool", lambda *a, **k: DummyTool("schedule_task")
    )
    monkeypatch.setattr(
        agent, "create_schedule_agent_task_tool", lambda *a, **k: DummyTool("schedule_agent")
    )
    monkeypatch.setattr(
        agent, "create_reaction_tool", lambda *a, **k: DummyTool("reaction_tool")
    )
    monkeypatch.setattr(
        agent, "create_agent_skill_loader_tool", lambda *a, **k: DummyTool("load_agent_skill")
    )
    # 默认配置仍请求 multimodal，但底层可因缺少 qwen_token 自动降级。
    # Agent 必须跟随 DB 当前实际模式，而不是原始配置值。
    monkeypatch.setattr(agent.plugin_config, "meme_embedding_mode", "multimodal")
    monkeypatch.setattr(agent.DB, "text_only", True)
    monkeypatch.setattr(agent.plugin_config, "proactive_private_message", False)

    await agent.create_chat_graph(
        FakeSession(),
        "user-private-1",
        None,
        "user-1",
        "Alice",
        history=[],
        is_private=True,
    )

    assert "search_similar_meme_by_id" not in captured_base_tools
    assert "search_similar_meme_by_id" not in captured_skills.get("meme_tools", [])
    assert captured_skills["meme_tools"] == ["search_meme_image", "send_meme_image"]
    assert "search_web" in captured_base_tools
    assert sorted(captured_skills["search_context_tools"]) == [
        "calculate_expression",
        "search_history_context",
    ]
