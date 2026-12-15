"""Single-operator simulation through stdin, using the Bot's real chat graph."""

import sys
import json
import asyncio
from typing import Literal
from contextlib import redirect_stdout
from collections import deque

from pydantic import Field, BaseModel
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage


class Push(BaseModel):
    scene: Literal["group", "private"] = "group"
    session: str = Field(default="demo", min_length=1, max_length=100)
    sender: str = Field(default="me", min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=16000)

    @classmethod
    def parse_line(cls, line: str) -> "Push":
        if line.lstrip().startswith("{"):
            return cls.model_validate_json(line)
        return cls(text=line.strip())

    @property
    def history_key(self) -> tuple[str, str, str]:
        return self.scene, self.session, self.sender if self.scene == "private" else ""


async def respond(model, push: Push, history: deque) -> list[str]:
    from nonebot_plugin_ai_groupmate.agent import plugin_config
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.prompts import build_chat_system_prompt, build_permission_prompt_parts
    from nonebot_plugin_ai_groupmate.agent.common_tools import finish, calculate_expression
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    replies = []

    @tool
    async def reply_user(content: str, next_step: Literal["continue", "end"] = "end") -> str:
        """在当前模拟会话里回复文字。最后一条用 end。"""
        replies.append(content)
        return tool_success("reply_sent", "已回复模拟会话", delivery_state="completed")

    permission, mute = build_permission_prompt_parts(False)
    prompt = build_chat_system_prompt(
        bot_name=plugin_config.bot_name,
        is_private=push.scene == "private",
        personality_setting=plugin_config.personality_setting,
        relation_context="",
        group_context="",
        recent_relations_context="",
        permission_status=permission,
        mute_tool_instruction=mute,
        reaction_tool_instruction="",
    )
    message = HumanMessage(content=f"[{push.sender}] {push.text}")
    graph = build_chat_graph(
        model,
        [reply_user, finish, calculate_expression],
        prompt.system_prompt + "\n当前模拟用户正在直接和你说话，回复用 reply_user。",
        limits=AgentRunLimits(max_llm_calls=5, llm_timeout_seconds=65),
    )
    await graph.ainvoke({"messages": [*history, message], "session_id": push.session, "request_id": None})
    history.append(message)
    history.extend(AIMessage(content=text) for text in replies)
    return replies


async def main() -> None:
    with redirect_stdout(sys.stderr):
        import nonebot

        nonebot.init(driver="~none", log_level="ERROR")
        if not nonebot.load_plugin("nonebot_plugin_ai_groupmate"):
            raise RuntimeError("未加载 AI Groupmate")
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import PlanError, simulation_plan

    plan = simulation_plan()
    if plan is None:
        raise SystemExit("未指定个人模拟模型")
    conversations = {}
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            push = Push.parse_line(line)
            history = conversations.setdefault(push.history_key, deque(maxlen=40))
            replies = await respond(plan, push, history)
            result = {"session": push.session, "replies": replies, "model": plan.model, "effort": plan.effort}
        except Exception as exc:
            result = {"error": str(exc) if isinstance(exc, PlanError) else type(exc).__name__}
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
