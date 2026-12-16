import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import HumanMessage


def stream(*events):
    payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)


def completed():
    message = {"type": "message", "content": [{"type": "output_text", "text": "ok"}]}
    return stream({"type": "response.completed", "response": {"output": [message]}})


@pytest.fixture
def transport(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import chatgpt_plan as plan

    responses, sent, logs, rejected = [], [], [], []
    client = httpx.AsyncClient

    def handle(request):
        sent.append(request)
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def token(home, previous=None):
        rejected.append(previous)
        return "refreshed" if previous else "original"

    monkeypatch.setattr(plan.httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handle), **kw))
    monkeypatch.setattr(plan, "access_token", token)
    monkeypatch.setattr(plan, "logger", SimpleNamespace(warning=logs.append), raising=False)
    monkeypatch.setattr(plan, "_RETRY_DELAY", 0, raising=False)
    return SimpleNamespace(responses=responses, sent=sent, logs=logs, rejected=rejected)


@pytest.mark.parametrize(("event", "hint", "diagnostic"), [
    ({"type": "response.failed", "response": {"error": {"code": "rate_limit_exceeded"}}}, "频繁", "code=rate_limit_exceeded"),
    ({"type": "response.incomplete", "response": {"incomplete_details": {"reason": "max_output_tokens"}}}, "长度", "reason=max_output_tokens"),
    ({"type": "response.incomplete", "response": {"incomplete_details": {"reason": "content_filter"}}}, "内容", "reason=content_filter"),
    ({"type": "response.incomplete"}, "未完成", "response.incomplete"),
    ({"type": "response.failed"}, "生成失败", "response.failed"),
    ({"type": "error", "code": "context_length_exceeded"}, "上下文", "code=context_length_exceeded"),
    ({"type": "error", "error": {"code": "subscription_sharing_usage_unavailable"}}, "额度", "code=subscription_sharing_usage_unavailable"),
    ({"type": "error", "code": "invalid_request_error"}, "请求", "code=invalid_request_error"),
    ({"type": "response.failed", "response": {"error": {"code": "invalid_image"}}}, "图片", "code=invalid_image"),
    ({"type": "error", "error": {"code": "model_not_found"}}, "模型", "code=model_not_found"),
])
async def test_failed_event_explains_cause_instead_of_http_200(transport, event, hint, diagnostic):
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import PlanError, ChatGPTPlan

    transport.responses.extend([stream({"type": "response.created"}, event), completed()])
    with pytest.raises(PlanError) as caught:
        await ChatGPTPlan("model").ainvoke("hello")
    message = str(caught.value)
    assert hint in message
    assert "HTTP 200" not in message
    assert "授权" not in message
    assert len(transport.sent) == 1
    assert any(event["type"] in line and diagnostic in line for line in transport.logs)


async def test_untrusted_error_fields_do_not_reach_logs_or_chat(transport):
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import PlanError, ChatGPTPlan

    detail = "private-detail\nBearer secret-value"
    event = {"type": "response.failed", "response": {
        "error": {"code": detail, "message": detail, "param": detail},
        "incomplete_details": {"reason": detail},
    }}
    transport.responses.append(stream(event))
    with pytest.raises(PlanError) as caught:
        await ChatGPTPlan("model").ainvoke("private-prompt")
    assert transport.logs
    combined = str(caught.value) + " ".join(transport.logs)
    assert all(value not in combined for value in ("private", "secret-value", "original", "Bearer", "HTTP 200"))
    assert len(transport.sent) == 1


async def test_retry_discards_partial_tool_call_before_graph_consumes_it(transport):
    from nonebot_plugin_ai_groupmate.agent.graph import _invoke_model_with_idle_timeout
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import ChatGPTPlan

    def reply_user(content: str):
        """Reply once."""

    model = ChatGPTPlan("model").bind_tools([reply_user])
    call = {"type": "function_call", "name": "reply_user", "call_id": "final", "arguments": '{"content":"once"}'}
    transport.responses.extend([
        stream(
            {"type": "response.function_call_arguments.delta", "delta": '{"content":"discard"}'},
            {"type": "response.failed", "response": {"error": {"code": "server_error", "message": "private-message"}}},
        ),
        stream({"type": "response.completed", "response": {"output": [call]}}),
    ])
    answer = await _invoke_model_with_idle_timeout(
        model, [HumanMessage(content="hello")], timeout_seconds=2, session_id="test", request_kwargs={},
    )
    assert [(c["id"], c["args"]) for c in answer.tool_calls] == [("final", {"content": "once"})]
    assert len(transport.sent) == 2
    assert transport.sent[0].content == transport.sent[1].content
    assert all(token is None for token in transport.rejected)
    assert any("server_error" in log and "retry=True" in log for log in transport.logs)
    assert "private-message" not in str(transport.logs)


@pytest.mark.parametrize("failure", [
    httpx.Response(503), httpx.ConnectError("private-details"), stream({"type": "error", "code": "server_error"}),
])
async def test_transient_failure_retries_without_refreshing_credentials(transport, failure):
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import ChatGPTPlan

    transport.responses.extend([failure, completed()])
    assert (await ChatGPTPlan("model").ainvoke("hello")).text == "ok"
    assert len(transport.sent) == 2
    assert all(token is None for token in transport.rejected)
    assert "private-details" not in str(transport.logs)


async def test_transient_stream_failure_stops_after_one_retry(transport):
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import PlanError, ChatGPTPlan

    failed = {"type": "response.failed", "response": {"error": {"type": "server_error", "code": None}}}
    transport.responses.extend([stream(failed), stream(failed), completed()])
    with pytest.raises(PlanError, match="暂时不可用"):
        await ChatGPTPlan("model").ainvoke("hello")
    assert len(transport.sent) == 2
    assert "retry=True" in transport.logs[0]
    assert "retry=False" in transport.logs[1]


@pytest.mark.parametrize(("statuses", "hint"), [
    ([503, 502], "稍后"), ([401, 401], "授权"), ([401, 503], "稍后"), ([429], "频繁"), ([400], "请求"),
])
async def test_http_failures_share_one_retry_budget(transport, statuses, hint):
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import PlanError, ChatGPTPlan

    transport.responses.extend([*(httpx.Response(s) for s in statuses), completed()])
    with pytest.raises(PlanError, match=hint):
        await ChatGPTPlan("model").ainvoke("hello")
    assert len(transport.sent) == len(statuses)
    assert [r for r in transport.rejected if r] == (["original"] if statuses[0] == 401 else [])
