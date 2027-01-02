import json
import asyncio
from typing import TYPE_CHECKING

import pytest
from langchain_core.tools import tool
from langchain_core.messages import AIMessage

if TYPE_CHECKING:
    from nonebot_plugin_ai_groupmate.agent.graph import AgentState


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [
    "finish", "finish()", "`finish`", [{"type": "text", "text": "finish"}],
    'finish(neutral, "闲聊插不上，正常围观")',
    'finish(group_feeling={"feeling": "neutral", "reason": "就是闲聊，看着挺轻松的", "evidence": [], "desired_reply_probability": null})',
])
@pytest.mark.parametrize("finalize", [False, True])
async def test_bare_finish_control_is_not_sent_as_text(content, finalize):
    from nonebot_plugin_ai_groupmate.agent.graph import BUDGET_FINALIZATION_FALLBACK, AgentRunLimits, build_chat_graph

    replies = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Capture messages sent to the conversation."""
        replies.append(content)
        return "sent"

    @tool("finish")
    def finish() -> str:
        """End without sending a message."""
        return ""

    @tool("search_web")
    async def search_web() -> str:
        """Return evidence."""
        return "found"

    responses = [AIMessage(content=content)]
    if finalize:
        responses.insert(0, AIMessage(content="", tool_calls=[{"name": "search_web", "args": {}, "id": "search"}]))
    model = _ToolSpyModel(responses)
    graph = build_chat_graph(model, [reply_user, finish, search_web], "system", limits=AgentRunLimits(max_llm_calls=1))
    result = await graph.ainvoke(_state(AIMessage(content="普通闲聊")))
    assert all(reply.strip("` ()").casefold() != "finish" for reply in replies)
    assert result["called_finish"] == 1
    if finalize:
        assert replies == [BUDGET_FINALIZATION_FALLBACK]
    else:
        assert replies == []
        assert result["reply_count"] == 0
        calls = [call for msg in result["messages"] if isinstance(msg, AIMessage) for call in msg.tool_calls]
        assert len(calls) == 1
        assert calls[0]["name"] == "finish"


@pytest.mark.asyncio
@pytest.mark.parametrize(("content", "explicit_reply", "expose_finish"), [
    ("finish", True, True),
    ("finish", False, False),
    ("finish 这个词表示结束。", False, True),
    ('finish("结束") 是工具调用示例', False, True),
    ('finish("好了")', True, True),
    ('finish("A") or finish("B")', False, True),
])
async def test_finish_word_remains_valid_conversation_text(content, explicit_reply, expose_finish):
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    replies = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Capture requested conversation text."""
        replies.append(content)
        return "sent"

    @tool("finish")
    def finish() -> str:
        """End the task."""
        return ""

    response = AIMessage(content="", tool_calls=[{"name": "reply_user", "args": {"content": content, "next_step": "end"}, "id": "reply"}]) if explicit_reply else AIMessage(content=content)
    tools = [reply_user, finish] if expose_finish else [reply_user]
    graph = build_chat_graph(_ToolSpyModel([response]), tools, "system")
    await graph.ainvoke(_state(AIMessage(content="解释这个单词")))
    assert replies == [content]


def test_image_search_policy_keeps_reply_and_limits_followup_searches():
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent.graph import _image_search_allowed_tools
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    messages = [AIMessage(content="", tool_calls=[{"name": "reverse_image_search", "args": {}, "id": "image"}]), ToolMessage(content=tool_success("matches", "found"), tool_call_id="image")]
    allowed = _image_search_allowed_tools(messages)
    assert allowed == {"reply_user", "finish", "search_web"}
    for i in range(2):
        messages.extend([AIMessage(content="", tool_calls=[{"name": "search_web", "args": {}, "id": str(i)}]), ToolMessage(content="found", tool_call_id=str(i))])
    assert _image_search_allowed_tools(messages) == {"reply_user", "finish"}
    assert _image_search_allowed_tools([]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("search_count", [0, 2])
async def test_image_search_guidance_matches_actual_verification_tool_availability(search_count):
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Verify candidate character information."""
        return "found"

    state = _state(AIMessage(content="", tool_calls=[{"name": "reverse_image_search", "args": {}, "id": "image"}]))
    state["messages"].append(ToolMessage(content=tool_success("matches", "candidate found"), tool_call_id="image"))
    for i in range(search_count):
        state["messages"].extend([
            AIMessage(content="", tool_calls=[{"name": "search_web", "args": {"query": "candidate"}, "id": str(i)}]),
            ToolMessage(content=tool_success("found", "evidence"), tool_call_id=str(i)),
        ])
    model = _ToolSpyModel([AIMessage(content="reply")])
    node = module._make_agent_node(model, [search_web], "system", {}, module.AgentRunLimits())
    await node(state)
    can_verify = "search_web" in model.bound_tool_names[-1]
    guidance = model.invoke_messages[-1][-1].content
    assert can_verify is (search_count == 0)
    assert ("仍可调用 search_web" in guidance) is can_verify
    assert ("没有可用的补查工具" in guidance) is not can_verify


def test_image_search_followup_answers_from_record_and_budget_finalizes():
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    state = _state(AIMessage(content="", tool_calls=[{"name": "get_last_image_search_result", "args": {}, "id": "record"}]))
    state["messages"].append(ToolMessage(content=tool_success("last_image_search_loaded", "record"), tool_call_id="record"))
    assert module._image_search_allowed_tools(state["messages"]) == {"reply_user", "finish"}
    state["llm_call_count"] = module.AgentRunLimits().max_llm_calls
    assert module._should_continue(state, module.AgentRunLimits()) == "finalize"


def test_image_search_failure_allows_only_one_retry():
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent.graph import _image_search_allowed_tools
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure

    messages = []
    for i in range(2):
        messages.extend([AIMessage(content="", tool_calls=[{"name": "reverse_image_search", "args": {}, "id": str(i)}]), ToolMessage(content=tool_failure("provider_unavailable", "failed", retryable=True), tool_call_id=str(i))])
        expected = {"reply_user", "finish", "reverse_image_search"} if i == 0 else {"reply_user", "finish"}
        assert _image_search_allowed_tools(messages) == expected


@pytest.mark.asyncio
async def test_image_search_policy_blocks_excess_searches_in_same_batch():
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success
    calls = []

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Search the web."""
        calls.append(query)
        return tool_success("found", "result")

    state = _state(AIMessage(content="", tool_calls=[{"name": "search_web", "args": {"query": str(i)}, "id": str(i)} for i in range(3)]))
    state["messages"] = [AIMessage(content="", tool_calls=[{"name": "reverse_image_search", "args": {}, "id": "image"}]), ToolMessage(content=tool_success("matches", "found"), tool_call_id="image"), *state["messages"]]
    node = module._make_tool_node({"search_web": search_web}, [search_web], {}, module.AgentRunLimits())
    result = await node(state)
    assert calls == ["0", "1"]
    assert json.loads(result["messages"][-1].content)["reason_code"] == "image_search_budget_reached"


@pytest.mark.asyncio
async def test_web_image_send_waits_for_model_to_read_preview():
    from nonebot_plugin_ai_groupmate.agent import graph as module

    sent = []

    @tool("preview_web_images")
    async def preview_web_images() -> str:
        """Preview images."""
        return "Actual image preview"

    @tool("send_web_image")
    async def send_web_image() -> str:
        """Send an image."""
        sent.append(True)
        return "sent"

    tools = [preview_web_images, send_web_image]
    node = module._make_tool_node({item.name: item for item in tools}, tools, {}, module.AgentRunLimits())
    state = _state(AIMessage(content="", tool_calls=[
        {"name": "preview_web_images", "args": {}, "id": "preview"},
        {"name": "send_web_image", "args": {}, "id": "send"},
    ]))
    result = await node(state)
    assert not sent
    assert json.loads(result["messages"][-1].content)["reason_code"] == "preview_review_required"
    state["messages"].extend(result["messages"])
    state["messages"].append(AIMessage(content="", tool_calls=[{"name": "send_web_image", "args": {}, "id": "send-next"}]))
    await node(state)
    assert sent == [True]


@pytest.mark.asyncio
async def test_image_generation_has_own_deadline_without_extending_other_tools():
    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    @tool("generate_image")
    async def generate_image() -> str:
        """Slow image call."""
        await asyncio.sleep(0.04)
        return tool_success("image_generated", "generated", data={"file_id": "test"})

    @tool("slow_other_tool")
    async def slow_other_tool() -> str:
        """Ordinary tool retains the general deadline."""
        await asyncio.sleep(0.04)
        return "done"

    generate_image.metadata = slow_other_tool.metadata = {"image_generation_timeout_seconds": 0.5}
    tools = [generate_image, slow_other_tool]
    node = module._make_tool_node({item.name: item for item in tools}, tools, {}, module.AgentRunLimits(tool_timeout_seconds=0.01))
    state = _state(AIMessage(content="", tool_calls=[{"name": "generate_image", "args": {}, "id": "image"}, {"name": "slow_other_tool", "args": {}, "id": "ordinary"}]))
    result = await node(state)
    assert result["tool_timeout_names"] == ["slow_other_tool"]
    assert json.loads(result["messages"][0].content)["reason_code"] == "image_generated"


@pytest.mark.asyncio
async def test_native_image_file_without_caption_counts_as_reply():
    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    @tool("send_file")
    async def send_file() -> str:
        """Deliver a generated image without a caption."""
        return tool_success("file_sent", "sent", data={"as_image": True, "text": ""}, delivery_state="completed")

    node = module._make_tool_node({"send_file": send_file}, [send_file], {}, module.AgentRunLimits())
    result = await node(_state(AIMessage(content="", tool_calls=[{"name": "send_file", "args": {}, "id": "send"}])))
    assert result["reply_count"] == 1
    assert result["reply_this_round"] == 1


def _state(message: AIMessage, *, tool_count: int = 0) -> "AgentState":
    return {
        "messages": [message],
        "session_id": "group-1",
        "request_id": None,
        "reply_count": 0,
        "tool_count": tool_count,
        "reply_this_round": 0,
        "reply_requires_continuation": False,
        "reaction_this_round": 0,
        "called_finish": 0,
        "llm_input_tokens": 0,
        "llm_output_tokens": 0,
        "llm_cached_tokens": 0,
        "llm_cache_creation_tokens": 0,
        "llm_call_count": 0,
        "llm_total_tokens": 0,
        "budget_finalization_attempted": False,
        "tool_timeout_count": 0,
        "tool_timeout_names": [],
        "tool_result_truncation_count": 0,
        "side_effect_duplicate_count": 0,
        "completed_side_effect_keys": [],
        "active_skills": [],
        "required_side_effect_completed": False,
        "required_side_effect_unavailable": False,
        "required_side_effect_success_count": 0,
        "required_side_effect_target_count": 1,
        "image_input_disabled": False,
    }


@pytest.mark.asyncio
async def test_model_and_tool_logs_share_request_trace(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.message_trace import trace_id

    @tool("lookup")
    async def lookup() -> str:
        """Return a test result."""
        return "ok"

    async def active(*args):
        return True

    monkeypatch.setattr(module, "is_request_active", active)
    response = AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "call"}])
    state = _state(AIMessage(content="private content"))
    state["request_id"] = "private-request"
    messages = []
    sink = module.logger.add(lambda message: messages.append(message.record["message"]))
    try:
        agent = module._make_agent_node(_ToolSpyModel([response]), [lookup], "system", {}, module.AgentRunLimits())
        output = await agent(state)
        state["messages"] += output["messages"]
        node = module._make_tool_node({"lookup": lookup}, [lookup], {}, module.AgentRunLimits())
        await node(state)
    finally:
        module.logger.remove(sink)
    marker = f"trace={trace_id('group-1', 'private-request')}"
    assert any("[AgentTrace] LLM " in line and marker in line for line in messages)
    assert any("[AgentTrace] 工具 " in line and marker in line for line in messages)
    assert all("private-request" not in line and "private content" not in line for line in messages if marker in line)


@pytest.mark.asyncio
async def test_direct_text_fallback_logs_correlated_tool_stage(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.message_trace import trace_id

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Record a reply."""
        return "sent"

    async def active(*args):
        return True

    monkeypatch.setattr(module, "is_request_active", active)
    state = _state(AIMessage(content="private text"))
    state["request_id"] = "private-request"
    messages = []
    sink = module.logger.add(lambda message: messages.append(message.record["message"]))
    try:
        node = module._make_tool_node({"reply_user": reply_user}, [reply_user], {}, module.AgentRunLimits())
        await node(state)
    finally:
        module.logger.remove(sink)
    lines = [line for line in messages if "[AgentTrace]" in line and "fallback=True" in line]
    assert len(lines) == 1
    assert f"trace={trace_id('group-1', 'private-request')}" in lines[0]
    assert "tool=reply_user" in lines[0]
    assert "private text" not in lines[0]


@pytest.mark.asyncio
async def test_blocked_direct_text_can_be_rewritten_before_delivery():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure

    delivered = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Capture delivered public text."""
        if "Qd" in content:
            return tool_failure("task_content_private", "请只报告公开进度。", retryable=True, delivery_state="not_attempted")
        delivered.append(content)
        return "sent"

    model = _ToolSpyModel([AIMessage(content="星禾，你手上有Qd。"), AIMessage(content="星禾，轮到你了。")])
    graph = build_chat_graph(model, [reply_user], "system")
    result = await graph.ainvoke(_state(AIMessage(content="轮到谁行动？")))
    assert delivered == ["星禾，轮到你了。"]
    assert result["reply_count"] == 1


@pytest.mark.asyncio
async def test_tool_limit_is_enforced_before_execution(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import graph as graph_module

    calls: list[str] = []

    @tool("count_call")
    async def count_call(label: str) -> str:
        """Record a tool call for testing."""
        calls.append(label)
        return label

    monkeypatch.setattr(graph_module, "MAX_TOOL_COUNT", 2)
    tool_node = graph_module._make_tool_node(
        {count_call.name: count_call},
        [count_call],
        {},
        graph_module.AgentRunLimits(),
    )
    result = await tool_node(
        _state(
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "count_call", "args": {"label": "first"}, "id": "1"},
                    {"name": "count_call", "args": {"label": "second"}, "id": "2"},
                ]
            ),
            tool_count=1,
        )
    )

    assert calls == ["first"]
    assert result["tool_count"] == 2
    assert "上限" in result["messages"][-1].content


class _ToolSpyModel:
    def __init__(self, responses: list[AIMessage]):
        self.responses = iter(responses)
        self.bound_tool_names: list[tuple[str, ...]] = []
        self.invoke_count = 0
        self.invoke_messages = []

    def bind_tools(self, tools):
        bound_tool_names: list[str] = []
        for bound_tool in tools:
            tool_name = (
                bound_tool.get("type")
                if isinstance(bound_tool, dict)
                else bound_tool.name
            )
            assert isinstance(tool_name, str)
            bound_tool_names.append(tool_name)
        self.bound_tool_names.append(tuple(bound_tool_names))
        return self

    def bind(self, *, tools):
        self.bound_tool_names.append(tuple(
            tool.get("type")
            if tool.get("type") != "function"
            else tool["function"]["name"]
            for tool in tools
        ))
        return self

    async def ainvoke(self, messages):
        self.invoke_count += 1
        self.invoke_messages.append(messages)
        return next(self.responses)


@pytest.mark.asyncio
@pytest.mark.parametrize("caption", ["", "这张给你"])
@pytest.mark.parametrize("delivery_tool", ["send_web_image", "send_meme_image"])
async def test_completed_image_ends_turn_before_unsolicited_followup(caption, delivery_tool):
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    sent = []

    @tool("send_web_image")
    async def send_web_image(image_id: str, text: str = "", next_step: str = "end") -> str:
        """Send the requested image."""
        sent.append(image_id)
        return tool_success("image_sent", "sent", data={"text": text}, delivery_state="completed")

    send_web_image.name = delivery_tool

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Send an extra message."""
        sent.append(content)
        return "sent"

    @tool("finish")
    def finish() -> str:
        """End the turn."""
        return ""

    model = _ToolSpyModel([
        AIMessage(content="", tool_calls=[{"name": delivery_tool, "args": {"image_id": "requested", "text": caption}, "id": "image"}]),
        AIMessage(content="", tool_calls=[{"name": "reply_user", "args": {"content": "unrequested", "next_step": "end"}, "id": "extra"}]),
        AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "end"}]),
    ])
    result = await build_chat_graph(model, [send_web_image, reply_user, finish], "system").ainvoke(_state(AIMessage(content="给张参考图")))
    assert sent == ["requested"]
    assert result["reply_count"] == 1
    assert model.invoke_count == 1


@pytest.mark.asyncio
async def test_image_continuation_delivers_remaining_requested_content():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    sent = []

    @tool("send_web_image")
    async def send_web_image(image_id: str, next_step: str = "end") -> str:
        """Deliver an image."""
        sent.append(image_id)
        return tool_success("image_sent", "sent", delivery_state="completed")

    model = _ToolSpyModel([
        AIMessage(content="", tool_calls=[{"name": "send_web_image", "args": {"image_id": "first", "next_step": "continue"}, "id": "one"}]),
        AIMessage(content="", tool_calls=[{"name": "send_web_image", "args": {"image_id": "second", "next_step": "end"}, "id": "two"}]),
    ])
    result = await build_chat_graph(model, [send_web_image], "system").ainvoke(_state(AIMessage(content="发两张图")))
    assert sent == ["first", "second"]
    assert result["reply_count"] == 2
    assert model.invoke_count == 2


@pytest.mark.parametrize("first_tool", ["search_web", "search_web_images"])
@pytest.mark.asyncio
async def test_tavily_quota_failure_blocks_further_searches_and_hides_tools(first_tool):
    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure

    calls = []

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Search the web."""
        calls.append("search_web")
        return tool_failure("quota_exhausted", "Tavily 搜索额度已用尽。", retryable=False)

    @tool("search_web_images")
    async def search_web_images(query: str) -> str:
        """Search for web images."""
        calls.append("search_web_images")
        return tool_failure("quota_exhausted", "Tavily 搜索额度已用尽。", retryable=False)

    @tool("reply_user")
    async def reply_user(content: str) -> str:
        """Reply to the user."""
        return "sent"

    @tool("calculate_expression")
    async def calculate_expression(expression: str) -> str:
        """Calculate an expression."""
        return "2"

    tools = [search_web, search_web_images, reply_user, calculate_expression]
    limits = module.AgentRunLimits(max_parallel_tools=1)
    node = module._make_tool_node({item.name: item for item in tools}, tools, {}, limits)
    state = _state(AIMessage(content="", tool_calls=[
        {"name": first_tool, "args": {"query": "first"}, "id": "first"},
        {"name": "search_web", "args": {"query": "different keywords"}, "id": "retry-web"},
        {"name": "search_web_images", "args": {"query": "different image"}, "id": "retry-image"},
    ]))
    result = await node(state)
    assert calls == [first_tool]
    assert all(json.loads(message.content)["reason_code"] == "quota_exhausted" for message in result["messages"])

    state["messages"].extend(result["messages"])
    model = _ToolSpyModel([AIMessage(content="搜索额度已用尽")])
    await module._make_agent_node(model, tools, "system", {}, limits)(state)
    assert model.bound_tool_names == [("reply_user", "calculate_expression")]
    state["messages"].append(AIMessage(content="", tool_calls=[
        {"name": "calculate_expression", "args": {"expression": "1+1"}, "id": "calculate"},
        {"name": "search_web", "args": {"query": "next round"}, "id": "next"},
    ]))
    # The normal parallel path must not sneak a blocked search into a batch
    # that starts with an unrelated, still-available tool.
    parallel_node = module._make_tool_node({item.name: item for item in tools}, tools, {}, module.AgentRunLimits())
    await parallel_node(state)
    assert calls == [first_tool]


def test_tavily_quota_guard_is_request_and_provider_scoped():
    from langchain_core.messages import ToolMessage, HumanMessage

    from nonebot_plugin_ai_groupmate.agent.graph import _web_search_quota_failures
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure

    failure = tool_failure("quota_exhausted", "quota exhausted")
    messages = [
        HumanMessage(content="search"),
        AIMessage(content="", tool_calls=[{"name": "reverse_image_search", "args": {}, "id": "google"}]),
        ToolMessage(content=failure, tool_call_id="google"),
    ]
    assert _web_search_quota_failures(messages) == {}
    messages.extend([
        AIMessage(content="", tool_calls=[{"name": "search_web", "args": {}, "id": "tavily"}]),
        ToolMessage(content=failure, tool_call_id="tavily"),
    ])
    assert _web_search_quota_failures(messages) == {"tavily": failure}
    messages.append(HumanMessage(content="try again after quota is restored"))
    assert _web_search_quota_failures(messages) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted", ["deepseek", "tavily"])
async def test_search_quota_does_not_disable_another_provider(exhausted):
    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure, tool_success

    calls = []

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Search with DeepSeek."""
        calls.append("deepseek")
        return tool_failure("quota_exhausted", "DeepSeek 余额不足", data={"provider": "deepseek"}) if exhausted == "deepseek" else tool_success("search_completed", "found")

    search_web.metadata = {"search_provider": "deepseek"}

    @tool("search_web_images")
    async def search_web_images(query: str) -> str:
        """Search with Tavily."""
        calls.append("tavily")
        return tool_failure("quota_exhausted", "Tavily 额度不足") if exhausted == "tavily" else tool_success("search_completed", "found")

    tools = [search_web, search_web_images]
    names = {"deepseek": "search_web", "tavily": "search_web_images"}
    other = "tavily" if exhausted == "deepseek" else "deepseek"
    state = _state(AIMessage(content="", tool_calls=[
        {"name": names[exhausted], "args": {"query": "first"}, "id": "first"},
        {"name": names[exhausted], "args": {"query": "retry"}, "id": "retry"},
        {"name": names[other], "args": {"query": "independent"}, "id": "other"},
    ]))
    limits = module.AgentRunLimits(max_parallel_tools=1)
    result = await module._make_tool_node({item.name: item for item in tools}, tools, {}, limits)(state)
    assert calls == [exhausted, other]
    state["messages"].extend(result["messages"])
    model = _ToolSpyModel([AIMessage(content="done")])
    await module._make_agent_node(model, tools, "system", {}, limits)(state)
    assert model.bound_tool_names == [(names[other],)]


@pytest.mark.asyncio
async def test_gpt_web_quota_still_allows_keyword_image_fallback(monkeypatch):
    import json
    from unittest.mock import AsyncMock

    import httpx
    from nonebot_plugin_ai_groupmate.agent import graph, image_search_tools
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure

    @tool("search_web")
    async def web(query: str) -> str:
        """Search public pages."""
        return tool_failure("quota_exhausted", "额度不足", data={"provider": "openai"})

    web.metadata = {"search_provider": "openai"}
    backup = AsyncMock()
    backup.ainvoke.return_value = {"images": ["https://gallery.example.org/image.jpg"]}
    monkeypatch.setattr(image_search_tools, "TavilySearch", lambda **_: backup)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: pytest.fail("retried exhausted OpenAI"))
    images, *_ = image_search_tools.create_web_image_tools(
        None, "group-1", None, bot_name="bot", openai_api_key="primary", tavily_api_key="backup",
    )
    tools = [web, images]
    state = _state(AIMessage(content="", tool_calls=[
        {"name": "search_web", "args": {"query": "photos"}, "id": "first"},
        {"name": "search_web_images", "args": {"query": "seascape"}, "id": "image"},
    ]))
    result = await graph._make_tool_node({item.name: item for item in tools}, tools, {}, graph.AgentRunLimits())(state)
    reply = json.loads(result["messages"][-1].content)
    assert reply["ok"] and reply["data"]["provider"] == "tavily"
    backup.ainvoke.assert_awaited_once_with({"query": "seascape"})


@pytest.mark.asyncio
async def test_agent_binds_provider_tools_without_registering_them_locally():
    from nonebot_plugin_ai_groupmate.agent.graph import (
        AgentRunLimits,
        _make_agent_node,
    )

    @tool("local_lookup")
    async def local_lookup(query: str) -> str:
        """Look up local test data."""
        return query

    model = _ToolSpyModel([AIMessage(content="done")])
    agent_node = _make_agent_node(
        model,
        [local_lookup],
        "system",
        {},
        AgentRunLimits(),
        builtin_tools=[{"type": "web_search"}],
    )

    await agent_node(_state(AIMessage(content="question")))

    assert model.bound_tool_names == [("local_lookup", "web_search")]


@pytest.mark.asyncio
async def test_parallel_safe_tools_run_concurrently_and_keep_result_order():
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent.graph import (
        AgentRunLimits,
        build_chat_graph,
    )
    from nonebot_plugin_ai_groupmate.agent.common_tools import finish

    started: set[str] = set()
    both_started = asyncio.Event()

    async def wait_for_peer(name: str) -> str:
        started.add(name)
        if len(started) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=0.5)
        return f"{name}-result"

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Search the web for testing."""
        return await wait_for_peer("search")

    @tool("calculate_expression")
    async def calculate_expression(expression: str) -> str:
        """Calculate an expression for testing."""
        return await wait_for_peer("calculate")

    model = _ToolSpyModel([
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_web", "args": {"query": "q"}, "id": "search-1"},
                {
                    "name": "calculate_expression",
                    "args": {"expression": "1+1"},
                    "id": "calculate-1",
                },
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}],
        ),
    ])
    graph = build_chat_graph(
        model,
        [search_web, calculate_expression, finish],
        "system",
        limits=AgentRunLimits(tool_timeout_seconds=1.0),
    )

    await graph.ainvoke(_state(AIMessage(content="question")))

    tool_messages = [
        message
        for message in model.invoke_messages[1]
        if isinstance(message, ToolMessage)
    ]
    assert started == {"search", "calculate"}
    assert [message.tool_call_id for message in tool_messages] == [
        "search-1",
        "calculate-1",
    ]
    assert [message.content for message in tool_messages] == [
        "search-result",
        "calculate-result",
    ]


@pytest.mark.asyncio
async def test_parallel_safe_tools_respect_configured_limit():
    from nonebot_plugin_ai_groupmate.agent.graph import (
        AgentRunLimits,
        build_chat_graph,
    )
    from nonebot_plugin_ai_groupmate.agent.common_tools import finish

    active = 0
    max_active = 0
    completed: list[str] = []

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Search the web while tracking test concurrency."""
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.02)
            completed.append(query)
            return query
        finally:
            active -= 1

    model = _ToolSpyModel([
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_web", "args": {"query": "1"}, "id": "search-1"},
                {"name": "search_web", "args": {"query": "2"}, "id": "search-2"},
                {"name": "search_web", "args": {"query": "3"}, "id": "search-3"},
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}],
        ),
    ])
    graph = build_chat_graph(
        model,
        [search_web, finish],
        "system",
        limits=AgentRunLimits(max_parallel_tools=2),
    )

    await graph.ainvoke(_state(AIMessage(content="question")))

    assert max_active == 2
    assert completed == ["1", "2", "3"]


@pytest.mark.asyncio
async def test_parallel_tool_failure_does_not_cancel_its_peer():
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.common_tools import finish

    completed: list[str] = []

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Fail a web search for testing."""
        await asyncio.sleep(0)
        raise RuntimeError(query)

    @tool("calculate_expression")
    async def calculate_expression(expression: str) -> str:
        """Complete a calculation despite a peer failure."""
        await asyncio.sleep(0)
        completed.append(expression)
        return "2"

    model = _ToolSpyModel([
        AIMessage(
            content="",
            tool_calls=[
                {"name": "search_web", "args": {"query": "boom"}, "id": "search-1"},
                {
                    "name": "calculate_expression",
                    "args": {"expression": "1+1"},
                    "id": "calculate-1",
                },
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}],
        ),
    ])
    graph = build_chat_graph(
        model,
        [search_web, calculate_expression, finish],
        "system",
    )

    await graph.ainvoke(_state(AIMessage(content="question")))

    tool_messages = [
        message
        for message in model.invoke_messages[1]
        if isinstance(message, ToolMessage)
    ]
    assert completed == ["1+1"]
    assert [message.tool_call_id for message in tool_messages] == [
        "search-1",
        "calculate-1",
    ]
    assert "tool_execution_failed" in str(tool_messages[0].content)
    assert tool_messages[1].content == "2"


@pytest.mark.asyncio
async def test_unknown_tools_remain_serial_by_default():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.common_tools import finish

    order: list[str] = []

    @tool("custom_first")
    async def custom_first(value: str) -> str:
        """Run the first stateful custom operation."""
        order.extend(["first:start", "first:end"])
        return value

    @tool("custom_second")
    async def custom_second(value: str) -> str:
        """Run the second stateful custom operation."""
        order.extend(["second:start", "second:end"])
        return value

    model = _ToolSpyModel([
        AIMessage(
            content="",
            tool_calls=[
                {"name": "custom_first", "args": {"value": "1"}, "id": "first-1"},
                {"name": "custom_second", "args": {"value": "2"}, "id": "second-1"},
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}],
        ),
    ])
    graph = build_chat_graph(
        model,
        [custom_first, custom_second, finish],
        "system",
    )

    await graph.ainvoke(_state(AIMessage(content="question")))

    assert order == ["first:start", "first:end", "second:start", "second:end"]


class _InvalidImageThenResponseModel:
    def __init__(self, response: AIMessage, error_message: str):
        self.response = response
        self.error_message = error_message
        self.invoke_messages = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.invoke_messages.append(messages)
        if len(self.invoke_messages) == 1:
            raise RuntimeError(self.error_message)
        return self.response


@pytest.mark.asyncio
@pytest.mark.parametrize("error_message", [
    "Error code: 400 - The image format is illegal and cannot be opened",
    "Error code: 400 - .messages[19].image[0]: You have uploaded an unsupported image. Please make sure your image is valid and has one of the following formats: webp, png, jpeg, and gif.",
    "Error code: 400 - The image you provided requires 31707 patches after processing, exceeding the limit of 30000. Please resize the image and try again.",
    (
        "Error code: 403 - Free accounts do not support multimodal "
        "functionality (image analysis)"
    ),
])
async def test_image_provider_error_retries_with_text_only_messages(error_message):
    from nonebot_plugin_ai_groupmate.agent.graph import (
        AgentRunLimits,
        _make_agent_node,
    )

    model = _InvalidImageThenResponseModel(
        AIMessage(content="recovered"),
        error_message,
    )
    agent_node = _make_agent_node(
        model,
        [],
        "system",
        {},
        AgentRunLimits(),
    )
    state = _state(AIMessage(content=[
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
    ]))

    result = await agent_node(state)

    assert len(model.invoke_messages) == 2
    assert any(
        isinstance(item, dict) and item.get("type") == "image_url"
        for message in model.invoke_messages[0]
        if isinstance(message.content, list)
        for item in message.content
    )
    assert not any(
        isinstance(item, dict) and item.get("type") == "image_url"
        for message in model.invoke_messages[1]
        if isinstance(message.content, list)
        for item in message.content
    )
    assert result["image_input_disabled"] is True
    assert result["llm_call_count"] == 2


def test_scoped_multimodal_error_notice_is_actionable_and_redacted():
    from nonebot_plugin_ai_groupmate.agent import _scoped_model_error_notice

    provider_error = RuntimeError(
        "Error code: 403 - Free accounts do not support multimodal "
        "functionality (image analysis); api_key=<REDACTED>"
    )

    notice = _scoped_model_error_notice(provider_error, ("group", "group-1"))

    assert notice is not None
    assert "不支持图片输入" in notice
    assert "/配置群API" in notice
    assert "<REDACTED>" not in notice


def test_global_model_error_does_not_generate_scoped_config_notice():
    from nonebot_plugin_ai_groupmate.agent import _scoped_model_error_notice

    notice = _scoped_model_error_notice(RuntimeError("Error code: 403"), None)

    assert notice is None


@pytest.mark.asyncio
async def test_agent_tracks_provider_usage_without_openai_callback():
    from nonebot_plugin_ai_groupmate.agent.graph import (
        AgentRunLimits,
        _make_agent_node,
    )

    model = _ToolSpyModel([
        AIMessage(
            content="done",
            usage_metadata={
                "input_tokens": 120,
                "output_tokens": 30,
                "total_tokens": 150,
            },
        )
    ])
    agent_node = _make_agent_node(model, [], "system", {}, AgentRunLimits())

    result = await agent_node(_state(AIMessage(content="question")))

    assert result["llm_input_tokens"] == 120
    assert result["llm_output_tokens"] == 30
    assert result["llm_total_tokens"] == 150


@pytest.mark.asyncio
async def test_skill_only_exposes_its_tools_after_loading():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    @tool("load_agent_skill")
    async def load_agent_skill(skill_name: str) -> str:
        """Load a skill instruction for testing."""
        return f"loaded {skill_name}"

    @tool("advanced_tool")
    async def advanced_tool() -> str:
        """A tool that requires the advanced skill."""
        return "done"

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "load_agent_skill",
                        "args": {"skill_name": "advanced"},
                        "id": "load-1",
                    }
                ]
            ),
            AIMessage(content="", tool_calls=[{"name": "advanced_tool", "args": {}, "id": "tool-1"}]),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}]),
        ]
    )
    graph = build_chat_graph(
        model,
        [load_agent_skill, advanced_tool, finish],
        "system",
        base_tools=[load_agent_skill, finish],
        tools_by_skill={"advanced": [advanced_tool]},
    )

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert model.bound_tool_names == [
        ("load_agent_skill", "finish"),
        ("load_agent_skill", "finish", "advanced_tool"),
    ]
    assert result["active_skills"] == ["advanced"]


@pytest.mark.asyncio
async def test_empty_model_response_is_corrected_once():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    sent: list[str] = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Send a corrected reply for testing."""
        sent.append(content)
        return "sent"

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel(
        [
            AIMessage(content=""),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "reply_user",
                    "args": {"content": "corrected", "next_step": "end"},
                    "id": "reply-1",
                }],
            ),
        ]
    )
    graph = build_chat_graph(model, [reply_user, finish], "system")

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert sent == ["corrected"]
    assert model.invoke_count == 2
    assert result["llm_call_count"] == 2


@pytest.mark.asyncio
async def test_repeated_empty_model_response_does_not_loop_forever():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel([AIMessage(content=""), AIMessage(content="")])
    graph = build_chat_graph(model, [finish], "system")

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert model.invoke_count == 2
    assert result["llm_call_count"] == 2


@pytest.mark.asyncio
async def test_reply_is_deferred_until_other_tool_work_finishes():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    events: list[str] = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Send a reply for testing."""
        events.append(f"reply:{content}")
        return "sent"

    @tool("load_agent_skill")
    async def load_agent_skill(skill_name: str) -> str:
        """Load a skill for testing."""
        events.append(f"load:{skill_name}")
        return f"loaded {skill_name}"

    @tool("save_preference")
    async def save_preference() -> str:
        """Persist a preference for testing."""
        events.append("save")
        return "saved"

    model = _ToolSpyModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "reply_user",
                        "args": {"content": "premature", "next_step": "end"},
                        "id": "reply-early",
                    },
                    {
                        "name": "load_agent_skill",
                        "args": {"skill_name": "memory"},
                        "id": "load-1",
                    },
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "save_preference",
                    "args": {},
                    "id": "save-1",
                }],
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "reply_user",
                    "args": {"content": "saved", "next_step": "end"},
                    "id": "reply-final",
                }],
            ),
        ]
    )
    graph = build_chat_graph(
        model,
        [reply_user, load_agent_skill, save_preference],
        "system",
        base_tools=[reply_user, load_agent_skill],
        tools_by_skill={"memory": [save_preference]},
    )

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert events == ["load:memory", "save", "reply:saved"]
    assert result["reply_count"] == 1
    assert result["active_skills"] == ["memory"]


@pytest.mark.asyncio
async def test_reply_with_end_stops_without_an_extra_model_call():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    sent: list[str] = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Send a reply for testing."""
        sent.append(content)
        return "sent"

    model = _ToolSpyModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "reply_user",
                        "args": {"content": "one message", "next_step": "end"},
                        "id": "reply-1",
                    }
                ],
            )
        ]
    )
    graph = build_chat_graph(model, [reply_user], "system")

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert sent == ["one message"]
    assert model.invoke_count == 1
    assert result["reply_requires_continuation"] is False


@pytest.mark.asyncio
async def test_ordered_message_counts_images_and_stops_after_confirmed_delivery():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    calls = []

    @tool("send_ordered_message")
    async def send_ordered_message(parts: list[dict[str, str]], next_step: str = "end") -> str:
        """Send one composed message."""
        calls.append(parts)
        return tool_success("message_sent", "sent", data={"meme_count": 2}, delivery_state="completed")

    model = _ToolSpyModel([AIMessage(content="", tool_calls=[{
        "name": "send_ordered_message", "args": {"parts": [{"type": "text", "text": "hello"}]}, "id": "ordered",
    }])])
    graph = build_chat_graph(model, [send_ordered_message], "system", required_side_effect_tool="send_meme_image", required_side_effect_count=2)
    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))
    assert len(calls) == 1
    assert result["reply_count"] == 1
    assert result["required_side_effect_completed"] is True
    assert model.invoke_count == 1


@pytest.mark.asyncio
async def test_ordered_background_submission_stops_further_replies():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    calls = []

    @tool("send_ordered_message")
    async def send_ordered_message(parts: list[dict[str, str]]) -> str:
        """Enqueue one composed message."""
        calls.append("queue")
        return tool_success("ordered_delivery_queued", "queued", data={"job_id": "job"})

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Send a text message."""
        calls.append("text")
        return "sent"

    model = _ToolSpyModel([AIMessage(content="", tool_calls=[
        {"name": "send_ordered_message", "args": {"parts": [{"type": "text", "text": "hello"}]}, "id": "ordered"},
        {"name": "reply_user", "args": {"content": "duplicate", "next_step": "end"}, "id": "text"},
    ])])
    graph = build_chat_graph(model, [send_ordered_message, reply_user], "system")
    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))
    assert calls == ["queue"]
    assert result["called_finish"] == 1
    assert model.invoke_count == 1


@pytest.mark.asyncio
async def test_reply_with_continue_returns_to_model_for_the_next_message():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    sent: list[str] = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Send a reply for testing."""
        sent.append(content)
        return "sent"

    model = _ToolSpyModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "reply_user",
                        "args": {"content": "first message", "next_step": "continue"},
                        "id": "reply-1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "reply_user",
                        "args": {"content": "second message", "next_step": "end"},
                        "id": "reply-2",
                    }
                ],
            ),
        ]
    )
    graph = build_chat_graph(model, [reply_user], "system")

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert sent == ["first message", "second message"]
    assert model.invoke_count == 2
    assert result["reply_count"] == 2


@pytest.mark.asyncio
async def test_failed_final_reply_returns_to_model_instead_of_ending():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Fail a reply for testing."""
        return json.dumps({"status": "failed", "message": "send failed"})

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "reply_user",
                        "args": {"content": "message", "next_step": "end"},
                        "id": "reply-1",
                    }
                ],
            ),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}]),
        ]
    )
    graph = build_chat_graph(model, [reply_user, finish], "system")

    await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert model.invoke_count == 2


@pytest.mark.asyncio
async def test_duplicate_side_effect_is_executed_once():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    calls: list[str] = []

    @tool("send_meme_image")
    async def send_meme_image(pic_id: str) -> str:
        """Record a side effect for testing."""
        calls.append(pic_id)
        return "sent"

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "send_meme_image", "args": {"pic_id": "42"}, "id": "send-1"},
                    {"name": "send_meme_image", "args": {"pic_id": "42"}, "id": "send-2"},
                ],
            ),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}]),
        ]
    )
    graph = build_chat_graph(model, [send_meme_image, finish], "system")

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert calls == ["42"]
    assert result["side_effect_duplicate_count"] == 1


@pytest.mark.asyncio
async def test_timed_out_side_effect_ends_run_without_retry():
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, build_chat_graph

    calls: list[str] = []

    @tool("send_meme_image")
    async def send_meme_image(pic_id: str) -> str:
        """Time out after the side effect may have been dispatched."""
        calls.append(pic_id)
        if len(calls) == 1:
            await asyncio.sleep(0.05)
        return "sent"

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    repeated_call = {"name": "send_meme_image", "args": {"pic_id": "42"}}
    model = _ToolSpyModel(
        [
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "send-1"}]),
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "send-2"}]),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}]),
        ]
    )
    graph = build_chat_graph(
        model,
        [send_meme_image, finish],
        "system",
        limits=AgentRunLimits(tool_timeout_seconds=0.01),
    )

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert calls == ["42"]
    assert model.invoke_count == 1
    assert result["tool_timeout_count"] == 1
    assert result["tool_timeout_names"] == ["send_meme_image"]
    assert result["side_effect_duplicate_count"] == 0
    assert result["called_finish"] == 1
    assert len(result["completed_side_effect_keys"]) == 1


@pytest.mark.asyncio
async def test_unknown_delivery_side_effect_ends_run_without_retry():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    calls: list[str] = []

    @tool("send_meme_image")
    async def send_meme_image(pic_id: str) -> str:
        """Report that dispatch started but its outcome is unknown."""
        calls.append(pic_id)
        return json.dumps({
            "schema_version": 1,
            "ok": False,
            "status": "failed",
            "reason_code": "delivery_failed",
            "message": "发送结果未知。",
            "retryable": False,
            "delivery_state": "unknown",
        })

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    repeated_call = {"name": "send_meme_image", "args": {"pic_id": "42"}}
    model = _ToolSpyModel(
        [
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "send-1"}]),
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "send-2"}]),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}]),
        ]
    )
    graph = build_chat_graph(model, [send_meme_image, finish], "system")

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert calls == ["42"]
    assert model.invoke_count == 1
    assert result["called_finish"] == 1
    assert len(result["completed_side_effect_keys"]) == 1


@pytest.mark.asyncio
async def test_raised_side_effect_error_ends_run_without_retry():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    calls: list[str] = []

    @tool("send_meme_image")
    async def send_meme_image(pic_id: str) -> str:
        """Raise after dispatch may have started."""
        calls.append(pic_id)
        raise RuntimeError("provider disconnected")

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    repeated_call = {"name": "send_meme_image", "args": {"pic_id": "42"}}
    model = _ToolSpyModel(
        [
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "send-1"}]),
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "send-2"}]),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}]),
        ]
    )
    graph = build_chat_graph(model, [send_meme_image, finish], "system")

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert calls == ["42"]
    assert model.invoke_count == 1
    assert result["called_finish"] == 1
    assert len(result["completed_side_effect_keys"]) == 1
    tool_result = json.loads(result["messages"][-1].content)
    assert tool_result["retryable"] is False
    assert tool_result["delivery_state"] == "unknown"


@pytest.mark.asyncio
async def test_raised_tool_error_reports_safe_failure_reason_to_model():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    @tool("lookup_data")
    async def lookup_data() -> str:
        """Raise an unexpected provider error."""
        raise ConnectionError("authorization=secret-value")

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel([
        AIMessage(content="", tool_calls=[{
            "name": "lookup_data",
            "args": {},
            "id": "lookup-1",
        }]),
        AIMessage(content="", tool_calls=[{
            "name": "finish",
            "args": {},
            "id": "finish-1",
        }]),
    ])
    graph = build_chat_graph(model, [lookup_data, finish], "system")

    await graph.ainvoke(_state(AIMessage(content="placeholder")))

    failure = json.loads(model.invoke_messages[1][-1].content)
    assert failure["reason_code"] == "tool_execution_failed"
    assert failure["retryable"] is True
    assert failure["data"]["error_type"] == "ConnectionError"
    assert "ConnectionError" in failure["message"]
    assert "secret-value" not in model.invoke_messages[1][-1].content


@pytest.mark.asyncio
async def test_failed_side_effect_can_be_retried():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    calls: list[str] = []

    @tool("send_meme_image")
    async def send_meme_image(pic_id: str) -> str:
        """Report one failure, then complete the same side effect."""
        calls.append(pic_id)
        status = "failed" if len(calls) == 1 else "sent"
        return json.dumps({"status": status})

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    repeated_call = {"name": "send_meme_image", "args": {"pic_id": "42"}}
    model = _ToolSpyModel(
        [
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "send-1"}]),
            AIMessage(content="", tool_calls=[{**repeated_call, "id": "send-2"}]),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}]),
        ]
    )
    graph = build_chat_graph(model, [send_meme_image, finish], "system")

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert calls == ["42", "42"]
    assert result["side_effect_duplicate_count"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("plain_finish", [False, True])
async def test_required_meme_send_blocks_text_and_finish_until_image_is_sent(plain_finish):
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    events: list[str] = []

    @tool("search_meme_image")
    async def search_meme_image(description: str) -> str:
        """Return one approved meme candidate."""
        events.append(f"search:{description}")
        return json.dumps({
            "success": True,
            "images": [{"pic_id": "42", "description": "震惊"}],
        })

    @tool("send_meme_image")
    async def send_meme_image(pic_id: str) -> str:
        """Send one approved meme candidate."""
        events.append(f"send:{pic_id}")
        return json.dumps({"status": "sent", "message": "sent"})

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel(
        [
            AIMessage(content="没找到，下次补上"),
            AIMessage(content="finish") if plain_finish else AIMessage(
                content="",
                tool_calls=[{"name": "finish", "args": {}, "id": "finish-early"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_meme_image",
                    "args": {"description": "震惊"},
                    "id": "search-1",
                }],
            ),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "send_meme_image",
                    "args": {"pic_id": "42"},
                    "id": "send-1",
                }],
            ),
        ]
    )
    graph = build_chat_graph(
        model,
        [search_meme_image, send_meme_image, finish],
        "system",
        required_side_effect_tool="send_meme_image",
    )

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert events == ["search:震惊", "send:42"]
    assert result["required_side_effect_completed"] is True
    assert result["called_finish"] == 1
    assert model.invoke_count == 4
    if plain_finish:
        from langchain_core.messages import ToolMessage

        recovered = [call for message in result["messages"] if isinstance(message, AIMessage) for call in message.tool_calls if call["name"] == "finish"]
        assert recovered
        assert any(isinstance(message, ToolMessage) and message.tool_call_id == recovered[0]["id"] for message in result["messages"])


@pytest.mark.asyncio
async def test_required_multi_meme_send_waits_for_distinct_images():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    events: list[str] = []

    @tool("search_meme_image")
    async def search_meme_image(description: str) -> str:
        """Return three approved meme candidates."""
        events.append(f"search:{description}")
        return json.dumps({
            "success": True,
            "count": 3,
            "images": [
                {"pic_id": "41", "description": "第一张"},
                {"pic_id": "42", "description": "第二张"},
                {"pic_id": "43", "description": "第三张"},
            ],
        })

    @tool("send_meme_image")
    async def send_meme_image(pic_id: str) -> str:
        """Send one approved meme candidate."""
        events.append(f"send:{pic_id}")
        return json.dumps({"status": "sent", "message": "sent"})

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel([
        AIMessage(content="", tool_calls=[{
            "name": "search_meme_image",
            "args": {"description": "龙图"},
            "id": "search-1",
        }]),
        *[
            AIMessage(content="", tool_calls=[{
                "name": "send_meme_image",
                "args": {"pic_id": str(pic_id)},
                "id": f"send-{pic_id}",
            }])
            for pic_id in (41, 42, 43)
        ],
    ])
    graph = build_chat_graph(
        model,
        [search_meme_image, send_meme_image, finish],
        "system",
        required_side_effect_tool="send_meme_image",
        required_side_effect_count=3,
    )
    state = _state(AIMessage(content="placeholder"))
    state["required_side_effect_target_count"] = 3

    result = await graph.ainvoke(state)

    assert events == ["search:龙图", "send:41", "send:42", "send:43"]
    assert result["required_side_effect_success_count"] == 3
    assert result["required_side_effect_target_count"] == 3
    assert result["required_side_effect_completed"] is True
    assert result["called_finish"] == 1
    assert model.invoke_count == 4


@pytest.mark.asyncio
async def test_required_meme_send_may_finish_when_search_pool_is_empty():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    @tool("search_meme_image")
    async def search_meme_image(description: str) -> str:
        """Report that the candidate pool is truly empty."""
        return json.dumps({
            "success": False,
            "images": [],
            "reason_code": "no_candidates",
        })

    @tool("send_meme_image")
    async def send_meme_image(pic_id: str) -> str:
        """This must not be called without a candidate."""
        raise AssertionError(pic_id)

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel(
        [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_meme_image",
                    "args": {"description": "震惊"},
                    "id": "search-1",
                }],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}],
            ),
        ]
    )
    graph = build_chat_graph(
        model,
        [search_meme_image, send_meme_image, finish],
        "system",
        required_side_effect_tool="send_meme_image",
    )

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert result["required_side_effect_unavailable"] is True
    assert result["required_side_effect_completed"] is False
    assert result["called_finish"] == 1


@pytest.mark.asyncio
async def test_long_tool_results_are_truncated_before_the_next_model_call():
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, build_chat_graph

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Return an oversized result for testing."""
        return "x" * 100

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel(
        [
            AIMessage(content="", tool_calls=[{"name": "search_web", "args": {"query": "x"}, "id": "search-1"}]),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}]),
        ]
    )
    graph = build_chat_graph(
        model,
        [search_web, finish],
        "system",
        limits=AgentRunLimits(tool_result_max_chars=20),
    )

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert result["tool_result_truncation_count"] == 1


@pytest.mark.asyncio
async def test_timed_out_search_cannot_finish_without_replying_to_user():
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, build_chat_graph

    replies: list[str] = []
    generated_reply = "我刚才联网查询时超时了，你可以给我一个更短的关键词再试。"

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Take too long for testing."""
        await asyncio.sleep(0.5)
        return query

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Record the user-visible reply for testing."""
        replies.append(content)
        return next_step

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel(
        [
            AIMessage(content="", tool_calls=[{"name": "search_web", "args": {"query": "x"}, "id": "search-1"}]),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "finish-1"}]),
            AIMessage(content="", tool_calls=[{
                "name": "reply_user",
                "args": {"content": generated_reply, "next_step": "end"},
                "id": "reply-1",
            }]),
        ]
    )
    graph = build_chat_graph(
        model,
        [search_web, reply_user, finish],
        "system",
        # Keep a wide gap between the executor timeout and the deliberately
        # slow search. A 1 ms timeout also made the lightweight reply tool
        # race the event loop under Python 3.13 + coverage.
        limits=AgentRunLimits(tool_timeout_seconds=0.05),
    )

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert model.invoke_count == 3
    assert result["tool_timeout_count"] == 1
    assert result["tool_timeout_names"] == ["search_web"]
    assert result["reply_count"] == 1
    assert replies == [generated_reply]


@pytest.mark.asyncio
async def test_provider_reported_search_timeout_cannot_finish_without_replying():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure

    replies: list[str] = []
    generated_reply = "联网搜索刚才超时了，我可以换一组关键词继续帮你查。"

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Return a timeout already handled by the search provider wrapper."""
        return tool_failure(
            "timeout",
            "联网搜索暂时超时，可以缩短关键词后重试一次。",
            retryable=True,
        )

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Record the user-visible reply for testing."""
        replies.append(content)
        return next_step

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    model = _ToolSpyModel(
        [
            AIMessage(content="", tool_calls=[{
                "name": "search_web",
                "args": {"query": "x"},
                "id": "search-1",
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "finish",
                "args": {},
                "id": "finish-1",
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "reply_user",
                "args": {"content": generated_reply, "next_step": "end"},
                "id": "reply-1",
            }]),
        ]
    )
    graph = build_chat_graph(model, [search_web, reply_user, finish], "system")

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert result["tool_timeout_count"] == 1
    assert result["tool_timeout_names"] == ["search_web"]
    assert result["reply_count"] == 1
    assert replies == [generated_reply]


@pytest.mark.asyncio
async def test_llm_call_budget_reserves_one_tool_free_answer():
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, build_chat_graph

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Return a search result for testing."""
        return query

    @tool("finish")
    def finish() -> str:
        """End this test graph."""
        return ""

    replies: list[str] = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Capture the final answer."""
        replies.append(content)
        return next_step

    model = _ToolSpyModel(
        [
            AIMessage(content="", tool_calls=[{"name": "search_web", "args": {"query": "x"}, "id": "search-1"}]),
            AIMessage(content="根据已取得的证据，结论如下。"),
        ]
    )
    graph = build_chat_graph(
        model,
        [search_web, finish, reply_user],
        "system",
        limits=AgentRunLimits(max_llm_calls=1),
    )

    result = await graph.ainvoke(_state(AIMessage(content="placeholder")))

    assert model.invoke_count == 2
    assert result["llm_call_count"] == 2
    assert result["budget_finalization_attempted"] is True
    assert replies == ["根据已取得的证据，结论如下。"]


@pytest.mark.asyncio
async def test_thirty_tool_calls_stop_search_and_deliver_one_final_answer():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    searches: list[str] = []
    replies: list[str] = []

    @tool("search_history_context")
    async def search_history_context(query: str) -> str:
        """Capture a history search."""
        searches.append(query)
        return "已核实的历史证据"

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Capture the final answer."""
        replies.append(content)
        return next_step

    model = _ToolSpyModel([
        AIMessage(content="", tool_calls=[
            {"name": "search_history_context", "args": {"query": str(i)}, "id": f"search-{i}"}
            for i in range(31)
        ]),
        AIMessage(content="这些是已经核实的往事；其他资料不足。"),
    ])
    graph = build_chat_graph(model, [search_history_context, reply_user], "system")
    result = await graph.ainvoke(_state(AIMessage(content="question")))

    assert searches == [str(i) for i in range(30)]
    assert result["tool_count"] == 30
    assert result["budget_finalization_attempted"] is True
    assert model.invoke_count == 2
    assert len(model.bound_tool_names) == 1
    assert replies == ["这些是已经核实的往事；其他资料不足。"]


def test_token_budget_routes_to_finalization_before_ending():
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, _should_continue

    state = _state(AIMessage(content="placeholder"))
    state["llm_total_tokens"] = 10

    assert _should_continue(state, AgentRunLimits(max_total_tokens=10)) == "finalize"


@pytest.mark.parametrize("budget", ["tools", "model_calls", "tokens"])
def test_budget_finishes_a_partial_answer_once(budget):
    from nonebot_plugin_ai_groupmate.agent import graph as module

    state = _state(AIMessage(content="已有一条事例，还需整理结论"))
    state["reply_count"] = 1
    state["reply_requires_continuation"] = True
    limits = module.AgentRunLimits()
    if budget == "tools":
        state["tool_count"] = module.MAX_TOOL_COUNT
    elif budget == "model_calls":
        state["llm_call_count"] = limits.max_llm_calls
    else:
        state["llm_total_tokens"] = limits.max_total_tokens
    assert module._should_continue(state, limits) == "finalize"
    state["budget_finalization_attempted"] = True
    assert module._should_continue(state, limits) == "end"


@pytest.mark.asyncio
async def test_token_budget_finalizes_with_user_visible_reply():
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, build_chat_graph

    replies: list[str] = []
    generated_reply = "这是根据已经查到的资料整理出的剧情概要。"

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Return a search result for testing."""
        return f"result for {query}"

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Record the user-visible reply for testing."""
        replies.append(content)
        return next_step

    model = _ToolSpyModel([
        AIMessage(
            content="",
            tool_calls=[{
                "name": "search_web",
                "args": {"query": "arcaea story"},
                "id": "search-1",
            }],
            usage_metadata={
                "input_tokens": 8,
                "output_tokens": 2,
                "total_tokens": 10,
            },
        ),
        AIMessage(content=generated_reply),
    ])
    graph = build_chat_graph(
        model,
        [search_web, reply_user],
        "system",
        limits=AgentRunLimits(max_total_tokens=10),
    )

    result = await graph.ainvoke(_state(AIMessage(content="question")))

    assert model.invoke_count == 2
    assert result["reply_count"] == 1
    assert replies == [generated_reply]


@pytest.mark.asyncio
async def test_token_budget_finalizer_failure_still_sends_fallback_reply():
    from nonebot_plugin_ai_groupmate.agent.graph import (
        BUDGET_FINALIZATION_FALLBACK,
        AgentRunLimits,
        build_chat_graph,
    )

    replies: list[str] = []

    @tool("search_web")
    async def search_web(query: str) -> str:
        """Return a search result for testing."""
        return query

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Record the user-visible reply for testing."""
        replies.append(content)
        return next_step

    class _FinalizerFailureModel(_ToolSpyModel):
        async def ainvoke(self, messages):
            if self.invoke_count == 1:
                self.invoke_count += 1
                self.invoke_messages.append(messages)
                raise RuntimeError("finalizer unavailable")
            return await super().ainvoke(messages)

    model = _FinalizerFailureModel([
        AIMessage(
            content="",
            tool_calls=[{
                "name": "search_web",
                "args": {"query": "x"},
                "id": "search-1",
            }],
            usage_metadata={
                "input_tokens": 8,
                "output_tokens": 2,
                "total_tokens": 10,
            },
        ),
    ])
    graph = build_chat_graph(
        model,
        [search_web, reply_user],
        "system",
        limits=AgentRunLimits(max_total_tokens=10),
    )

    result = await graph.ainvoke(_state(AIMessage(content="question")))

    assert model.invoke_count == 2
    assert result["reply_count"] == 1
    assert replies == [BUDGET_FINALIZATION_FALLBACK]


def test_default_agent_token_budget_is_2m():
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits

    assert ScopedConfig().agent_max_total_tokens == 2_000_000
    assert AgentRunLimits().max_total_tokens == 2_000_000


@pytest.mark.asyncio
async def test_partial_rollback_session_is_recovered_before_tool_execution():
    from nonebot_plugin_ai_groupmate.agent.graph import _recover_db_session

    class _Session:
        is_active = False

        def __init__(self):
            self.rollback_count = 0

        async def rollback(self):
            self.rollback_count += 1
            self.is_active = True

    session = _Session()
    await _recover_db_session(session)

    assert session.rollback_count == 1
    assert session.is_active is True


@pytest.mark.asyncio
async def test_successful_tool_commits_before_returning_to_model():
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, _make_tool_node

    class _Session:
        def __init__(self):
            self.commit_count = 0

        async def commit(self):
            self.commit_count += 1

    @tool("database_tool")
    async def database_tool() -> str:
        """Pretend to write through the shared database session."""
        return "done"

    session = _Session()
    tool_node = _make_tool_node(
        {database_tool.name: database_tool},
        [database_tool],
        {},
        AgentRunLimits(),
        db_session=session,
    )

    await tool_node(
        _state(
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "database_tool", "args": {}, "id": "tool-1"}
                ],
            )
        )
    )

    assert session.commit_count == 1


@pytest.mark.asyncio
async def test_stream_progress_survives_single_call_timeout():
    from langchain_core.messages import AIMessageChunk

    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, _make_agent_node

    class StreamingModel(_ToolSpyModel):
        async def astream(self, messages, **kwargs):
            for _ in range(8):
                await asyncio.sleep(0.02)
                yield AIMessageChunk(content="", additional_kwargs={"reasoning_content": "thinking "})
            yield AIMessageChunk(content="done", usage_metadata={"input_tokens": 3, "output_tokens": 8, "total_tokens": 11, "input_token_details": {}, "output_token_details": {}})

        async def ainvoke(self, messages, **kwargs):
            result = None
            async for chunk in self.astream(messages, **kwargs):
                result = chunk if result is None else result + chunk
            assert result is not None
            return result

    node = _make_agent_node(StreamingModel([]), [], "system", {}, AgentRunLimits(llm_timeout_seconds=0.1))
    result = await node(_state(AIMessage(content="question")))
    message = result["messages"][0]
    assert type(message) is AIMessage
    assert message.content == "done"
    assert message.additional_kwargs["reasoning_content"] == "thinking " * 8
    assert message.usage_metadata is not None
    assert message.usage_metadata["total_tokens"] == 11


@pytest.mark.asyncio
@pytest.mark.parametrize("first_chunk", [False, True])
async def test_stream_idle_timeout_closes_without_returning_partial_tools(first_chunk):
    from langchain_core.messages import AIMessageChunk

    from nonebot_plugin_ai_groupmate.agent.graph import _invoke_model_with_idle_timeout

    closed = asyncio.Event()

    class Model:
        async def astream(self, messages, **kwargs):
            try:
                if first_chunk:
                    yield AIMessageChunk(content="", tool_call_chunks=[{"type": "tool_call_chunk", "name": "reply_user", "args": '{"text":', "id": "call", "index": 0}])
                await asyncio.Event().wait()
            finally:
                closed.set()

    with pytest.raises(asyncio.TimeoutError):
        await _invoke_model_with_idle_timeout(Model(), [], timeout_seconds=0.05, session_id="test", request_kwargs={})
    assert closed.is_set()


@pytest.mark.asyncio
async def test_stream_cancellation_closes_upstream():
    from langchain_core.messages import AIMessageChunk

    from nonebot_plugin_ai_groupmate.agent.graph import _invoke_model_with_idle_timeout

    started = asyncio.Event()
    closed = asyncio.Event()

    class Model:
        async def astream(self, messages, **kwargs):
            try:
                yield AIMessageChunk(content="partial")
                started.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

    task = asyncio.create_task(_invoke_model_with_idle_timeout(Model(), [], timeout_seconds=10, session_id="test", request_kwargs={}))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()


@pytest.mark.asyncio
async def test_openai_sse_reasoning_resets_idle_timeout_and_assembles_tools():
    import httpx
    from pydantic import SecretStr
    from langchain_openai import ChatOpenAI

    from nonebot_plugin_ai_groupmate.agent.graph import _invoke_model_with_idle_timeout

    class SSEBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            deltas = [{"reasoning_content": "thinking"}] * 8 + [
                {"tool_calls": [{"index": 0, "id": "call", "type": "function", "function": {"name": "reply_user", "arguments": '{"text":'}}]},
                {"tool_calls": [{"index": 0, "function": {"arguments": '"done"}'}}]},
            ]
            for delta in deltas:
                await asyncio.sleep(0.2)
                event = {"id": "reply", "object": "chat.completion.chunk", "created": 0, "model": "test", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
                yield ("data: " + json.dumps(event) + "\n\n").encode()
            yield b"data: [DONE]\n\n"

    def handler(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=SSEBody())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = ChatOpenAI(model="test", api_key=SecretStr("test"), base_url="https://test.invalid/v1", http_async_client=client, max_retries=0)
        response = await _invoke_model_with_idle_timeout(model, [AIMessage(content="question")], timeout_seconds=1.0, session_id="test", request_kwargs={})
    assert type(response) is AIMessage
    assert response.tool_calls == [{"name": "reply_user", "args": {"text": "done"}, "id": "call", "type": "tool_call"}]


@pytest.mark.asyncio
async def test_budget_finalizer_uses_stream_progress():
    from langchain_core.messages import AIMessageChunk

    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, _make_budget_finalizer_node

    class Model:
        async def astream(self, messages, **kwargs):
            for _ in range(8):
                await asyncio.sleep(0.02)
                yield AIMessageChunk(content="answer ")

    node = _make_budget_finalizer_node(Model(), "system", AgentRunLimits(llm_timeout_seconds=0.1))
    result = await node(_state(AIMessage(content="question")))
    assert result["messages"][0].content.strip() == ("answer " * 8).strip()


@pytest.mark.asyncio
@pytest.mark.parametrize("direct", [False, True])
async def test_progress_promise_is_not_sent_as_completed_reply(direct):
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    replies = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Record a reply."""
        replies.append(content)
        return "sent"

    promise = "神社那条函数题等下我推一下再回你 别催"
    response = AIMessage(content=promise) if direct else AIMessage(content="", tool_calls=[
        {"name": "reply_user", "args": {"content": promise, "next_step": "end"}, "id": "promise"},
        {"name": "finish", "args": {}, "id": "finish"},
    ])
    answer = "目前无法完成证明，卡在递推关系的收敛性，不能确定答案。"
    model = _ToolSpyModel([response, AIMessage(content=answer)])
    graph = build_chat_graph(model, [reply_user], "system")
    await graph.ainvoke(_state(AIMessage(content="你推出来了吗")))
    assert replies == [answer]
    assert model.invoke_count == 2


@pytest.mark.parametrize("text", [
    "还在推 这递归套娃套得我头疼",
    "？你才杂鱼 我这不还在这给你推题呢",
    "等我查一下再回你",
    "我稍后再回你",
])
def test_progress_reply_detection(text):
    from nonebot_plugin_ai_groupmate.agent.graph import _is_progress_only_reply
    assert _is_progress_only_reply(text)


@pytest.mark.parametrize("text", [
    "目前无法完成证明，缺少初始条件。",
    "答案是 42，代入递推公式可验证。",
    "他说“等下我推一下再回你”，实际上没有继续。",
    "你还在推吗？",
    "我还在查，但已确认错误来自参数缺失。",
])
def test_progress_guard_allows_results_limitations_and_quotes(text):
    from nonebot_plugin_ai_groupmate.agent.graph import _is_progress_only_reply
    assert not _is_progress_only_reply(text)


@pytest.mark.asyncio
@pytest.mark.parametrize("observation", [False, True])
async def test_progress_promise_requires_a_result_only_for_requested_work(observation):
    from nonebot_plugin_ai_groupmate.agent.graph import COMPLETION_RULE, INCOMPLETE_REPLY_FALLBACK, build_chat_graph
    replies = []

    @tool("reply_user")
    async def reply_user(content: str, next_step: str) -> str:
        """Record a reply."""
        replies.append(content)
        return "sent"

    model = _ToolSpyModel([AIMessage(content="还在推 这递归套娃套得我头疼")] * 2)
    graph = build_chat_graph(model, [reply_user], "system", proactive_observation=observation)
    await graph.ainvoke(_state(AIMessage(content="question")))
    assert replies == ([] if observation else [INCOMPLETE_REPLY_FALLBACK])
    assert model.invoke_count == (1 if observation else 2)
    assert (COMPLETION_RULE in str(model.invoke_messages)) is not observation


def test_confirmed_schedule_can_promise_later_reply():
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent.graph import _has_unfinished_reply
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure, tool_success

    call = AIMessage(content="", tool_calls=[{"name": "schedule_agent_task", "args": {}, "id": "schedule"}])
    response = AIMessage(content="我稍后再回你")
    assert not _has_unfinished_reply(response, [call, ToolMessage(content=tool_success("scheduled", "ok"), tool_call_id="schedule")])
    assert _has_unfinished_reply(response, [call, ToolMessage(content=tool_failure("failed", "error"), tool_call_id="schedule")])


@pytest.mark.asyncio
async def test_finalizer_cannot_send_another_progress_promise():
    from nonebot_plugin_ai_groupmate.agent.graph import INCOMPLETE_REPLY_FALLBACK, AgentRunLimits, _make_budget_finalizer_node
    node = _make_budget_finalizer_node(_ToolSpyModel([AIMessage(content="等我查一下再回你")]), "system", AgentRunLimits())
    result = await node(_state(AIMessage(content="question")))
    assert result["messages"][0].content == INCOMPLETE_REPLY_FALLBACK


@pytest.mark.asyncio
async def test_progress_correction_respects_model_call_budget():
    from nonebot_plugin_ai_groupmate.agent.graph import INCOMPLETE_REPLY_FALLBACK, AgentRunLimits, _make_agent_node
    model = _ToolSpyModel([AIMessage(content="还在推 这递归套娃套得我头疼")])
    node = _make_agent_node(model, [], "system", {}, AgentRunLimits(max_llm_calls=1))
    result = await node(_state(AIMessage(content="question")))
    assert result["messages"][0].content == INCOMPLETE_REPLY_FALLBACK
    assert model.invoke_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", ["model_calls", "tokens", "tools"])
@pytest.mark.parametrize("preview", [False, True])
async def test_generated_file_can_be_delivered_after_processing_budget(budget, preview, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    file_id = "b" * 32
    sent, replies = [], []

    @tool("run_code")
    async def run_code() -> str:
        """Generate an image."""
        return tool_success("code_executed", "generated", data={"files": [{"file_id": file_id, "name": "desert_boss.png"}]})

    @tool("send_file")
    async def send_file(file_id: str) -> str:
        """Deliver a saved file."""
        sent.append(file_id)
        return tool_success("file_sent", "sent", delivery_state="completed")

    @tool("read_file")
    async def read_file(file_id: str) -> list[dict]:
        """Return a real multimodal preview result."""
        return [{"type": "text", "text": tool_success("image_read", "previewed", data={"file_id": file_id})},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,cGljdHVyZQ=="}}]

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Capture visible text."""
        replies.append(content)
        return "sent"

    responses = [
        AIMessage(content="", tool_calls=[{"name": "run_code", "args": {}, "id": "generate"}], usage_metadata={"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}),
        AIMessage(content="", tool_calls=[{"name": "send_file", "args": {"file_id": file_id}, "id": "deliver"}]),
    ]
    if preview:
        responses.insert(1, AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_id": file_id}, "id": "preview"}], usage_metadata={"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}))
    model = _ToolSpyModel(responses)
    steps = 2 if preview else 1
    limits = AgentRunLimits(max_llm_calls=steps) if budget == "model_calls" else AgentRunLimits(max_total_tokens=steps * 10 if budget == "tokens" else 128000)
    if budget == "tools":
        monkeypatch.setattr(module, "MAX_TOOL_COUNT", steps)
    graph = build_chat_graph(model, [run_code, read_file, send_file, reply_user], "system", limits=limits)
    result = await graph.ainvoke(_state(AIMessage(content="画好后发给我")))
    assert sent == [file_id]
    assert replies == []
    assert model.bound_tool_names[-1] == ("send_file",)
    assert result["budget_finalization_attempted"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("finalize", [False, True])
async def test_raw_dsml_is_never_forwarded_as_a_reply(finalize):
    from nonebot_plugin_ai_groupmate.agent.graph import AgentRunLimits, build_chat_graph

    replies = []

    @tool("search_web")
    async def search_web() -> str:
        """Return evidence."""
        return "found"

    @tool("reply_user")
    async def reply_user(content: str, next_step: str = "end") -> str:
        """Capture visible text."""
        replies.append(content)
        return "sent"

    raw = '<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name="send_file">internal-file-id</｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>'
    responses = [AIMessage(content=raw)]
    if finalize:
        responses.insert(0, AIMessage(content="", tool_calls=[{"name": "search_web", "args": {}, "id": "search"}]))
    graph = build_chat_graph(_ToolSpyModel(responses), [search_web, reply_user], "system", limits=AgentRunLimits(max_llm_calls=1))
    await graph.ainvoke(_state(AIMessage(content="发图")))
    assert len(replies) == 1
    assert "DSML" not in replies[0]
    assert "internal-file-id" not in replies[0]


@pytest.mark.asyncio
async def test_sixteen_model_calls_fit_graph_recursion_budget():
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph

    @tool("search_web")
    async def search_web() -> str:
        """Return evidence."""
        return "found"

    @tool("finish")
    def finish() -> str:
        """Finish the task."""
        return ""

    model = _ToolSpyModel([
        *[AIMessage(content="", tool_calls=[{"name": "search_web", "args": {}, "id": str(i)}]) for i in range(15)],
        AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "done"}]),
    ])
    result = await build_chat_graph(model, [search_web, finish], "system").ainvoke(_state(AIMessage(content="question")))
    assert result["llm_call_count"] == 16
    assert model.invoke_count == 16
    assert result["called_finish"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["unknown_file", "run_code"])
async def test_delivery_finalizer_rejects_new_work_and_unknown_files(requested):
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    @tool("send_file")
    async def send_file(file_id: str) -> str:
        """Deliver a saved file."""
        raise AssertionError("the finalizer must not dispatch tools itself")

    file_id = "b" * 32
    state = _state(AIMessage(content="", tool_calls=[{"name": "run_code", "args": {}, "id": "generate"}]))
    state["messages"].append(ToolMessage(content=tool_success("code_executed", "generated", data={"files": [{"file_id": file_id}]}), tool_call_id="generate"))
    call = {"name": "send_file", "args": {"file_id": "c" * 32}, "id": "bad"} if requested == "unknown_file" else {"name": "run_code", "args": {"code": "print(1)"}, "id": "bad"}
    model = _ToolSpyModel([AIMessage(content="", tool_calls=[call])])
    result = await module._make_budget_finalizer_node(model, "system", module.AgentRunLimits(), delivery_tool=send_file)(state)
    assert result["messages"][0].tool_calls == []
    assert result["messages"][0].content == module.TOOL_MARKUP_FALLBACK


def test_delivery_finalizer_excludes_deleted_files():
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent.graph import _pending_generated_file_ids
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    deleted, final = "a" * 32, "b" * 32
    messages = [
        AIMessage(content="", tool_calls=[{"name": "run_code", "args": {}, "id": "generate"}]),
        ToolMessage(content=tool_success("code_executed", "generated", data={"files": [{"file_id": deleted}, {"file_id": final}]}), tool_call_id="generate"),
        AIMessage(content="", tool_calls=[{"name": "delete_file", "args": {"file_id": deleted}, "id": "delete"}]),
        ToolMessage(content=tool_success("file_deleted", "deleted", data={"file_ids": [deleted]}), tool_call_id="delete"),
    ]
    assert _pending_generated_file_ids(messages) == {final}


def test_delivery_finalizer_never_retries_a_previously_attempted_file():
    from langchain_core.messages import ToolMessage

    from nonebot_plugin_ai_groupmate.agent.graph import _pending_generated_file_ids
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure, tool_success

    file_id = "b" * 32
    messages = [
        AIMessage(content="", tool_calls=[{"name": "run_code", "args": {}, "id": "generate"}]),
        ToolMessage(content=tool_success("code_executed", "generated", data={"files": [{"file_id": file_id}]}), tool_call_id="generate"),
        AIMessage(content="", tool_calls=[{"name": "send_file", "args": {"file_id": file_id}, "id": "send"}]),
        ToolMessage(content=tool_failure("file_send_failed", "unknown", delivery_state="unknown"), tool_call_id="send"),
    ]
    assert _pending_generated_file_ids(messages) == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "unknown", "failed", "previous_request"])
async def test_delivery_reply_guidance_only_follows_confirmed_current_file_delivery(outcome):
    from langchain_core.messages import ToolMessage, HumanMessage

    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.prompts import DELIVERED_FILE_REPLY_RULE
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_failure, tool_success

    result = tool_success("file_sent", "sent", delivery_state="completed") if outcome in {"completed", "previous_request"} else tool_failure("file_send_failed", "not confirmed", delivery_state="unknown" if outcome == "unknown" else "not_attempted")
    state = _state(AIMessage(content="", tool_calls=[{"name": "send_file", "args": {"file_id": "b" * 32}, "id": "send"}]))
    state["messages"].append(ToolMessage(content=result, tool_call_id="send"))
    if outcome == "previous_request":
        state["messages"].append(HumanMessage(content="下一个问题"))
    model = _ToolSpyModel([AIMessage(content="这轮结果。")])
    await module._make_agent_node(model, [], "system", {}, module.AgentRunLimits())(state)
    injected = any(DELIVERED_FILE_REPLY_RULE in str(message.content) for message in model.invoke_messages[0])
    assert injected is (outcome == "completed")


@pytest.mark.asyncio
async def test_task_conclusion_requires_committed_archive_before_reply():
    from nonebot_plugin_ai_groupmate.agent import graph as module

    pending = {}
    def track(code, **data):
        module._track_task_update(pending, {"ok": True, "reason_code": code, "data": data})

    track("task_read", name="排班", completed=False, purpose="conclude")
    state = _state(AIMessage(content="排班结束"))
    state["pending_task_updates"] = pending
    node = module._make_tool_node({}, [], {}, module.AgentRunLimits())
    result = await node(state)
    assert result["called_finish"] == 0
    assert result["reply_count"] == 0
    assert "排班" in result["messages"][0].content
    for name, completed in [("其他任务", True), ("排班", False)]:
        track("task_saved", name=name, completed=completed)
        assert pending == {"排班": "conclude"}
    track("task_saved", name="排班", completed=True)
    assert not pending
    track("task_read", name="排班", completed=False, purpose="inspect")
    assert not pending


@pytest.mark.asyncio
async def test_personalized_distribution_waits_for_saved_record():
    from nonebot_plugin_ai_groupmate.agent import graph as module
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    delivered = []

    @tool
    async def send_private_message(target_user_id: str, content: str) -> str:
        """Deliver a test message."""
        delivered.append((target_user_id, content))
        return tool_success("sent", "sent", delivery_state="completed")

    @tool
    async def save_task_record() -> str:
        """Commit the allocation."""
        return tool_success("task_saved", "saved")

    tools = [send_private_message, save_task_record]
    node = module._make_tool_node({t.name: t for t in tools}, tools, {}, module.AgentRunLimits())
    sends = [{"name": "send_private_message", "args": {"target_user_id": str(i), "content": f"分工{i}"}, "id": f"dm{i}"} for i in range(2)]
    result = await node(_state(AIMessage(content="", tool_calls=sends)))
    assert delivered == []
    assert [json.loads(m.content)["reason_code"] for m in result["messages"]] == ["distribution_record_required"] * 2
    save_call = {"name": "save_task_record", "args": {}, "id": "save"}
    await node(_state(AIMessage(content="", tool_calls=[save_call, *sends])))
    assert delivered == [("0", "分工0"), ("1", "分工1")]
    # A one-off personal message is still immediately deliverable.
    await node(_state(AIMessage(content="", tool_calls=sends[:1])))
    assert len(delivered) == 3
