"""OneBot can include the original message even if it arrived during downtime."""

import asyncio
from types import SimpleNamespace
from typing import Any, cast
from datetime import datetime
from unittest.mock import AsyncMock

import pytest
from test_image_generation import png


def event_payload() -> dict[str, Any]:
    return {
        "time": 200, "self_id": 9001, "post_type": "message", "sub_type": "normal",
        "message_type": "group", "user_id": 103, "group_id": 91234, "message_id": -222,
        "message": [{"type": "text", "data": {"text": "这张图是什么"}}],
        "raw_message": "这张图是什么", "font": 0, "sender": {"user_id": 103, "nickname": "Bob"},
        "reply": {
            "time": 84, "self_id": 9001, "group_id": 91234, "message_type": "group",
            "message_id": -111, "real_id": -111, "sender": {"user_id": 102, "nickname": "Alice"},
            "message": [{"type": "image", "data": {"file": "a.jpg", "url": "https://multimedia.nt.qq.com.cn/download?rkey=test"}}],
        },
    }


@pytest.mark.parametrize("structured", [True, False])
@pytest.mark.parametrize("stored", [False, True])
async def test_quoted_image_reaches_chat_after_missed_inbound(monkeypatch, tmp_path, structured, stored):
    from nonebot_plugin_orm import get_session
    from nonebot.adapters.onebot.v11 import GroupMessageEvent

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent import web_fetch
    from nonebot_plugin_ai_groupmate.model import ChatHistory, ChatHistorySchema
    from nonebot_plugin_ai_groupmate.config import ScopedConfig

    payload = event_payload()
    group = str(91234 + 2 * int(stored) + int(structured))
    payload["group_id"] = payload["reply"]["group_id"] = int(group)
    event = GroupMessageEvent.model_validate(payload)
    bot = SimpleNamespace(self_id="9001", adapter=SimpleNamespace(get_name=lambda: "OneBot V11"))
    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(agent.plugin_config, "message_refactor_pilot_groups", [group] if structured else [])
    monkeypatch.setattr(agent, "resolve_session_chat_config", lambda **kw: ScopedConfig(chat_multimodal=True))
    download = AsyncMock(return_value=SimpleNamespace(data=png()))
    monkeypatch.setattr(web_fetch, "download_public_url", download)
    captured = {}

    class Graph:
        async def ainvoke(self, state, **kwargs):
            captured["prompt"] = state["messages"][-1].content
            return {**state, "called_finish": 1, "llm_call_count": 1}

    monkeypatch.setattr(agent, "create_chat_graph", AsyncMock(return_value=(Graph(), None, "")))
    monkeypatch.setattr(agent, "record_token_usage", AsyncMock())
    monkeypatch.setattr(agent, "update_active_thread", AsyncMock())
    current = ChatHistorySchema(msg_id=999999, session_id=group, user_id="103", user_name="Bob", content_type="text",
                                content="id: -222\n回复id: -111\n这张图是什么", created_at=datetime.now())
    async with get_session() as db:
        if stored:
            db.add(ChatHistory(session_id=group, user_id="102", user_name="Alice", content_type="text",
                               content="id: -111\n原消息已在本地"))
            await db.commit()
        await agent.choice_response_strategy(db, group, None, [current], "103", "Bob", bot_id="9001",
                                             bot=cast(Any, bot), event=event, group_members=[], reply_to_id="-111")
    prompt = captured["prompt"]
    if stored:
        assert "原消息已在本地" in str(prompt)
        download.assert_not_awaited()
        return
    assert "引用图1" in str(prompt), "quoted image was missing from the model input"
    assert isinstance(prompt, list)
    image, = [part for part in prompt if part["type"] == "image_url"]
    assert image["image_url"]["url"].startswith("data:image/")
    assert "rkey" not in str(prompt)
    download.assert_awaited_once()


@pytest.mark.parametrize("change", [
    {"message_id": -112}, {"group_id": 91235}, {"self_id": 9002}, {"message_type": "private"},
])
async def test_never_use_quote_from_another_scope_or_message(monkeypatch, change):
    from nonebot.adapters.onebot.v11 import GroupMessageEvent

    from nonebot_plugin_ai_groupmate.agent import web_fetch
    from nonebot_plugin_ai_groupmate.agent.onebot_quote import embedded_quote

    payload = event_payload()
    payload["reply"].update(change)
    bot = SimpleNamespace(self_id="9001", adapter=SimpleNamespace(get_name=lambda: "OneBot V11"))
    download = AsyncMock()
    monkeypatch.setattr(web_fetch, "download_public_url", download)
    assert await embedded_quote(cast(Any, bot), GroupMessageEvent.model_validate(payload), "91234", False, "-111") is None
    download.assert_not_awaited()


@pytest.mark.parametrize(("url", "expected"), [("https://gchat.qpic.cn/a", 1), ("https://notqq.com/id", 0), ("file:///tmp/x", 0)])
async def test_unavailable_quoted_image_keeps_caption_only(monkeypatch, url, expected):
    from nonebot.adapters.onebot.v11 import GroupMessageEvent

    from nonebot_plugin_ai_groupmate.agent import web_fetch
    from nonebot_plugin_ai_groupmate.agent.onebot_quote import embedded_quote

    payload = event_payload()
    payload["reply"]["message"][0]["data"]["url"] = url
    payload["reply"]["message"].append({"type": "text", "data": {"text": "原图说明"}})
    bot = SimpleNamespace(self_id="9001", adapter=SimpleNamespace(get_name=lambda: "OneBot V11"))
    download = AsyncMock(side_effect=asyncio.TimeoutError())
    monkeypatch.setattr(web_fetch, "download_public_url", download)
    assert await embedded_quote(cast(Any, bot), GroupMessageEvent.model_validate(payload), "91234", False, "-111") == (
        ("Alice", "原图说明"), [], True,
    )
    assert download.await_count == expected


@pytest.mark.parametrize("sender", [103, 120])
async def test_private_quote_has_to_belong_to_this_peer_or_bot(sender):
    from nonebot.adapters.onebot.v11 import PrivateMessageEvent

    from nonebot_plugin_ai_groupmate.agent.onebot_quote import embedded_quote

    payload = event_payload()
    for obj in (payload, payload["reply"]):
        obj.pop("group_id")
        obj["message_type"] = "private"
    payload["sub_type"] = "friend"
    payload["reply"]["sender"]["user_id"] = sender
    payload["reply"]["message"] = [{"type": "text", "data": {"text": "前一句"}}]
    bot = SimpleNamespace(self_id="9001", adapter=SimpleNamespace(get_name=lambda: "OneBot V11"))
    quote = await embedded_quote(cast(Any, bot), PrivateMessageEvent.model_validate(payload), "103", True, "-111")
    assert quote == ((("Alice", "前一句"), [], False) if sender == 103 else None)
