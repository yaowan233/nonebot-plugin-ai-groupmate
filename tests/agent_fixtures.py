from uuid import uuid4
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool


class Explorer:
    def __init__(self):
        self.inputs = []
        self.decisions = []
        self.tools = []
        self.schemas = []

    def bind_tools(self, tools):
        tools = [t if isinstance(t, dict) else convert_to_openai_tool(t) for t in tools]
        self.tools.append({t["function"]["name"] for t in tools})
        self.schemas.append({t["function"]["name"]: t["function"]["parameters"] for t in tools})
        return self

    async def ainvoke(self, messages, **kwargs):
        # Random message and tool call IDs can contain the same digits as a private draft.
        payload = [
            (msg.content, [call["args"] for call in getattr(msg, "tool_calls", [])])
            for msg in messages
        ]
        self.inputs.append(str(payload))
        decision = self.decisions.pop(0)
        if isinstance(decision, Exception):
            raise decision
        name, args = decision
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}])


@pytest.fixture
def explorer(monkeypatch):
    from nonebot_plugin_ai_groupmate import agent, plugin_config

    model = Explorer()
    monkeypatch.setattr(agent, "get_chat_model", lambda: model)
    monkeypatch.setattr(agent, "record_token_usage", AsyncMock())
    monkeypatch.setattr(plugin_config, "personality_setting", "偏爱有奇妙节奏的东西")
    monkeypatch.setattr(plugin_config, "initiative_enabled", True)
    monkeypatch.setattr(plugin_config, "proactive_observation_enabled", True)
    return model
