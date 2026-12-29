from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from nonebot.adapters import Bot, Event
from langchain_core.messages import AIMessage


def test_unaddressed_message_does_not_sample_proactive_reaction(monkeypatch):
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


def test_explicit_reaction_request_detection():
    import nonebot_plugin_ai_groupmate as plugin

    assert plugin._is_explicit_reaction_request("给这条消息点个表情")
    assert plugin._is_explicit_reaction_request("回应表情")
    assert plugin._is_explicit_reaction_request("reaction一下")
    assert not plugin._is_explicit_reaction_request("这个表情是什么意思")
    assert not plugin._is_explicit_reaction_request("miyuki多发点表情包")
    assert plugin._is_explicit_meme_request("miyuki多发点表情包")
    assert plugin._is_explicit_meme_request("随便发点表情")
    assert not plugin._is_explicit_meme_request("miyuki你发一下图")
    assert not plugin._is_explicit_meme_request("图呢")
    assert plugin._is_explicit_meme_request("来几张龙图表情包")
    assert plugin._is_explicit_meme_request("发五张卡通猫娘表情包")


@pytest.mark.parametrize("text", [
    "你搜图搜到了什么",
    "搜图结果是什么",
    "你找图找到了什么",
    "这个表情包是什么意思",
    "为什么给我发表情包",
    "不要发表情包，告诉我搜索结果",
    "帮我搜图 初音未来",
])
def test_image_search_and_questions_do_not_force_meme_only_mode(text):
    import nonebot_plugin_ai_groupmate as plugin

    assert not plugin._is_explicit_meme_request(text)


def test_explicit_meme_send_count_is_parsed_and_capped():
    import nonebot_plugin_ai_groupmate as plugin

    assert plugin._get_explicit_meme_send_count("发一个表情包") == 1
    assert plugin._get_explicit_meme_send_count("发3张表情包") == 3
    assert plugin._get_explicit_meme_send_count("发五张卡通猫娘表情包") == 5
    assert plugin._get_explicit_meme_send_count("发10张表情包") == 5
    assert plugin._get_explicit_meme_send_count("多发点表情包") == 3
    assert plugin._get_explicit_meme_send_count("来几张龙图表情包") == 3
    assert plugin._get_explicit_meme_send_count("今天聊点别的") == 1


@pytest.mark.asyncio
async def test_proactive_reaction_gatekeeper_uses_a_lightweight_boundary(monkeypatch):
    from nonebot_plugin_ai_groupmate import agent

    captured_messages = []

    class FakeFlashModel:
        async def ainvoke(self, messages):
            captured_messages.extend(messages)
            return AIMessage(content="YES")

    monkeypatch.setattr(agent, "get_gatekeeper_model", lambda: FakeFlashModel())

    result = await agent.check_if_should_reply(
        "Alice: 笑死我了",
        "这条消息适合轻量回应",
        "bot",
        proactive_reaction_only=True,
    )

    assert result is True
    assert "主动 reaction 采样" in captured_messages[0].content
    assert "提问、求助" in captured_messages[0].content


@pytest.mark.asyncio
async def test_proactive_reaction_graph_only_exposes_reaction_or_finish(monkeypatch):
    from nonebot_plugin_ai_groupmate import agent

    captured_base_tools: list[str] = []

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

    monkeypatch.setattr(agent, "get_user_relation_context", empty_context)
    monkeypatch.setattr(agent, "get_group_context", empty_context)
    monkeypatch.setattr(agent, "get_recent_relations_context", empty_context)
    monkeypatch.setattr(agent, "build_registered_agent_extensions", no_extensions)
    monkeypatch.setattr(agent, "get_chat_model", lambda: object())
    monkeypatch.setattr(agent, "is_onebot_context", lambda bot, event: True)
    monkeypatch.setattr(agent, "build_chat_graph", fake_build_chat_graph)

    await agent.create_chat_graph(
        FakeSession(),
        "group-1",
        None,
        "user-1",
        "Alice",
        history=[],
        is_private=False,
        proactive_reaction_only=True,
    )

    assert captured_base_tools == ["add_message_reaction", "finish"]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_private", [False, True])
@pytest.mark.parametrize("reaction_required", [False, True])
async def test_onebot_graph_only_exposes_group_reaction(monkeypatch, is_private, reaction_required):
    from nonebot_plugin_ai_groupmate import agent

    captured_base_tools: list[str] = []
    required_tools = []

    class FakeSession:
        async def commit(self):
            return None

    async def empty_context(*args: Any, **kwargs: Any) -> str:
        return ""

    async def no_extensions(*args: Any, **kwargs: Any):
        return [], [], []

    def fake_build_chat_graph(model, tools, system_prompt, **kwargs):
        captured_base_tools.extend(tool.name for tool in kwargs["base_tools"])
        required_tools.append(kwargs["required_side_effect_tool"])
        return object()

    monkeypatch.setattr(agent, "get_user_relation_context", empty_context)
    monkeypatch.setattr(agent, "get_group_context", empty_context)
    monkeypatch.setattr(agent, "get_recent_relations_context", empty_context)
    monkeypatch.setattr(agent, "build_registered_agent_extensions", no_extensions)
    monkeypatch.setattr(agent, "get_chat_model", lambda: object())
    monkeypatch.setattr(agent, "is_onebot_context", lambda bot, event: True)
    monkeypatch.setattr(agent, "build_chat_graph", fake_build_chat_graph)

    await agent.create_chat_graph(
        FakeSession(),
        "group-1",
        None,
        "user-1",
        "Alice",
        history=[],
        is_private=is_private,
        reaction_required=reaction_required,
    )

    assert ("add_message_reaction" in captured_base_tools) is (not is_private)
    assert required_tools == (["add_message_reaction"] if reaction_required and not is_private else [None])


@pytest.mark.asyncio
@pytest.mark.parametrize("message_id", [123, -123])
async def test_reaction_tool_applies_to_the_current_numeric_message(monkeypatch, message_id):
    from nonebot.adapters import Bot, Event

    from nonebot_plugin_ai_groupmate.agent import reaction

    calls: list[dict[str, Any]] = []
    added: list[Any] = []

    async def fake_message_reaction(emoji: str, **kwargs: Any) -> None:
        calls.append({"emoji": emoji, **kwargs})

    monkeypatch.setattr(reaction, "is_onebot_context", lambda bot, event: True)
    monkeypatch.setattr(reaction, "message_reaction", fake_message_reaction)

    db_session = SimpleNamespace(add=added.append)
    event = SimpleNamespace(message_id=message_id, message_type="group")
    tool = reaction.create_reaction_tool(
        db_session,
        "group-1",
        None,
        "bot",
        cast(Bot, SimpleNamespace()),
        cast(Event, event),
    )

    result = json.loads(await tool.ainvoke({"mood": "like"}))

    assert result["status"] == "succeeded"
    assert result["delivery_state"] == "completed"
    assert "已对当前触发消息" in result["message"]
    assert calls[0]["message_id"] is None
    assert calls[0]["event"] is event
    assert len(added) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("target_id", ["-456", "id: -456"])
async def test_reaction_tool_accepts_explicit_signed_transport_id(monkeypatch, target_id):
    from nonebot.adapters import Bot, Event

    from nonebot_plugin_ai_groupmate.agent import reaction

    calls = []

    async def apply(_emoji, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(reaction, "is_onebot_context", lambda *_: True)
    monkeypatch.setattr(reaction, "message_reaction", apply)
    async def resolve(_db, _session_id, requested, **_kwargs):
        return requested
    monkeypatch.setattr(reaction, "resolve_reply_target", resolve, raising=False)
    tool = reaction.create_reaction_tool(SimpleNamespace(add=lambda _: None, commit=AsyncMock()), "group", None, "bot", cast(Bot, SimpleNamespace()), cast(Event, SimpleNamespace(message_id=123, message_type="group")))
    result = json.loads(await tool.ainvoke({"mood": "like", "target_msg_id": target_id}))
    assert result["status"] == "succeeded"
    assert calls[0]["message_id"] == "-456"


@pytest.mark.asyncio
async def test_reaction_rejects_unscoped_message_without_sending(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import reaction

    calls = []
    async def apply(_emoji, **kwargs):
        calls.append(kwargs)
    async def resolve(_db, _session_id, _requested, **_kwargs):
        raise ValueError("not in this conversation")
    monkeypatch.setattr(reaction, "is_onebot_context", lambda *_: True)
    monkeypatch.setattr(reaction, "message_reaction", apply)
    monkeypatch.setattr(reaction, "resolve_reply_target", resolve, raising=False)
    tool = reaction.create_reaction_tool(SimpleNamespace(add=lambda _: None, commit=AsyncMock()), "group", None, "bot",
                                         cast(Bot, SimpleNamespace()), cast(Event, SimpleNamespace(message_id=123, message_type="group")))
    result = json.loads(await tool.ainvoke({"mood": "like", "target_msg_id": "456"}))
    assert result["reason_code"] == "invalid_reaction_target"
    assert calls == []


@pytest.mark.asyncio
async def test_reaction_does_not_redirect_invalid_explicit_target(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import reaction

    calls = []
    async def apply(_emoji, **kwargs):
        calls.append(kwargs)
    monkeypatch.setattr(reaction, "is_onebot_context", lambda *_: True)
    monkeypatch.setattr(reaction, "message_reaction", apply)
    tool = reaction.create_reaction_tool(SimpleNamespace(add=lambda _: None), "group", None, "bot",
                                         cast(Bot, SimpleNamespace()), cast(Event, SimpleNamespace(message_id=123, message_type="group")))
    result = json.loads(await tool.ainvoke({"mood": "like", "target_msg_id": "不清楚是哪一条"}))
    assert result["reason_code"] == "invalid_reaction_target"
    assert calls == []


@pytest.mark.asyncio
async def test_reaction_does_not_redirect_a_missing_target_to_current_message(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import reaction

    calls = []
    async def apply(_emoji, **kwargs):
        calls.append(kwargs["message_id"])
        raise RuntimeError("msg not found")
    async def resolve(_db, _session_id, requested, **_kwargs):
        return requested
    monkeypatch.setattr(reaction, "is_onebot_context", lambda *_: True)
    monkeypatch.setattr(reaction, "message_reaction", apply)
    monkeypatch.setattr(reaction, "resolve_reply_target", resolve, raising=False)
    tool = reaction.create_reaction_tool(SimpleNamespace(add=lambda _: None, commit=AsyncMock()), "group", None, "bot",
                                         cast(Bot, SimpleNamespace()), cast(Event, SimpleNamespace(message_id=123, message_type="group")))
    result = json.loads(await tool.ainvoke({"mood": "like", "target_msg_id": "456"}))
    assert result["reason_code"] == "reaction_target_not_found"
    assert calls == ["456"]


@pytest.mark.asyncio
async def test_reaction_resolves_history_in_the_current_group_only(monkeypatch):
    from uuid import uuid4

    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent import reaction
    from nonebot_plugin_ai_groupmate.model import ChatHistory

    group = f"reaction-scope-{uuid4()}"
    calls = []

    async def apply(_emoji, **kwargs):
        calls.append(kwargs["message_id"])

    monkeypatch.setattr(reaction, "is_onebot_context", lambda *_: True)
    monkeypatch.setattr(reaction, "message_reaction", apply)
    async with get_session() as db:
        db.add(ChatHistory(session_id=group, user_id="alice", user_name="Alice", content_type="text", content="id: 456\nhello"))
        db.add(ChatHistory(session_id="another-" + group, user_id="alice", user_name="Alice", content_type="text", content="id: 789\nother"))
        await db.commit()
        tool = reaction.create_reaction_tool(db, group, None, "bot", cast(Bot, SimpleNamespace()),
                                             cast(Event, SimpleNamespace(message_id=123, message_type="group")))
        found = json.loads(await tool.ainvoke({"mood": "like", "target_msg_id": "456"}))
        rejected = json.loads(await tool.ainvoke({"mood": "like", "target_msg_id": "789"}))
        assert found["status"] == "succeeded"
        assert rejected["reason_code"] == "invalid_reaction_target"
        assert calls == ["456"]


@pytest.mark.asyncio
async def test_private_reaction_is_rejected_before_calling_group_only_api(monkeypatch):
    from nonebot.adapters import Bot, Event

    from nonebot_plugin_ai_groupmate.agent import reaction

    calls = []

    async def reject_private(_emoji, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("只支持群聊消息")

    monkeypatch.setattr(reaction, "is_onebot_context", lambda *_: True)
    monkeypatch.setattr(reaction, "message_reaction", reject_private)
    tool = reaction.create_reaction_tool(SimpleNamespace(add=lambda _: None), "private-user", None, "bot", cast(Bot, SimpleNamespace()), cast(Event, SimpleNamespace(message_id=123, message_type="private")))
    result = json.loads(await tool.ainvoke({"mood": "like"}))
    assert result["delivery_state"] == "not_attempted"
    assert result["reason_code"] == "private_reaction_unsupported"
    assert not calls
