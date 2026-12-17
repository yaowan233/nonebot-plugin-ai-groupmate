import json
import time
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import jwt
import httpx
import pytest
from jwt.algorithms import RSAAlgorithm
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage, SystemMessage
from cryptography.hazmat.primitives.asymmetric import rsa


def test_callback_checks_state_and_registration():
    from nonebot_plugin_ai_groupmate.chatgpt_auth import PlanError, _callback

    callback = "/auth/callback?state=valid&code=one"
    assert _callback(callback + "&client_id=client", "valid", None) == ("client", "one")
    assert _callback(callback, "valid", "client") == ("client", "one")
    for url, client in [
        (callback, None),
        (callback + "&state=other", "client"),
        (callback + "&client_id=other", "client"),
        (callback.replace("valid", "bad"), "client"),
        (callback + "&error=access_denied", "client"),
    ]:
        with pytest.raises(PlanError):
            _callback(url, "valid", client)


def test_sign_in_verifies_identity_and_scope(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import chatgpt_auth as auth

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    claims = {
        "sub": "account",
        "iss": auth.ISSUER,
        "aud": "client",
        "exp": time.time() + 600,
        "iat": time.time(),
        "nonce": "nonce",
    }
    scope = ""

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json={"keys": [{**jwk, "kid": "key"}]})
        token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "key"})
        return httpx.Response(
            200,
            json={
                "id_token": token,
                "access_token": "access",
                "refresh_token": "refresh",
                "scope": scope,
                "expires_in": 3600,
            },
        )

    real = httpx.Client
    monkeypatch.setattr(
        auth.httpx, "Client", lambda **kwargs: real(transport=httpx.MockTransport(handle), **kwargs)
    )
    with pytest.raises(auth.PlanError):
        auth._exchange(tmp_path, "client", {}, {}, "nonce")
    scope = auth.PLAN_SCOPE
    with pytest.raises(auth.PlanError):
        auth._exchange(tmp_path, "client", {}, {}, "wrong")
    with pytest.raises(jwt.InvalidAudienceError):
        auth._exchange(tmp_path, "other", {}, {}, "nonce")
    assert not (tmp_path / "account.json").exists()
    account = auth._exchange(tmp_path, "client", {}, {}, "nonce")
    assert account["sub"] == "account"
    claims["sub"] = "different"
    with pytest.raises(auth.PlanError):
        auth._exchange(tmp_path, "client", {}, account, "nonce")
    assert auth._credentials(tmp_path)["sub"] == "account"


async def test_refresh_serializes_and_rotates(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import chatgpt_auth as auth

    home = tmp_path / "test"
    auth._protect(home)
    auth._save(
        home / "account.json",
        {
            "client_id": "client",
            "scopes": [auth.PLAN_SCOPE],
            "id_token": "id",
            "sub": "one",
            "refresh_token": "initial",
            "access_token": "stale",
            "expires_at": 0,
        },
    )
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, json={"access_token": "new", "refresh_token": "rotated", "expires_in": 3600})

    real = httpx.Client
    monkeypatch.setattr(
        auth.httpx, "Client", lambda **kwargs: real(transport=httpx.MockTransport(handle), **kwargs)
    )
    results = await asyncio.gather(*(asyncio.to_thread(auth.access_token, home, "stale") for _ in range(4)))
    assert results == ["new"] * 4
    assert len(requests) == 1
    assert str(requests[0].url) == auth.TOKEN_URL
    assert b"refresh_token=initial" in requests[0].content
    assert auth._credentials(home)["refresh_token"] == "rotated"


def _mock_stream(monkeypatch, events, *, reject_once=False, content_type="text/event-stream"):
    from nonebot_plugin_ai_groupmate.agent import chatgpt_plan as plan

    requests = []

    def handle(request):
        requests.append(request)
        if reject_once and len(requests) == 1:
            return httpx.Response(401)
        return httpx.Response(
            200,
            headers={"content-type": content_type} if content_type else {},
            content="".join("data: " + json.dumps(event) + "\n\n" for event in events).encode(),
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        plan.httpx, "AsyncClient", lambda **kwargs: real(transport=httpx.MockTransport(handle), **kwargs)
    )
    monkeypatch.setattr(plan, "access_token", lambda home, rejected: "updated" if rejected else "old")
    return requests


@pytest.mark.parametrize("content_type", ["text/event-stream", None])
async def test_stream_in_graph_and_tool_roundtrip(monkeypatch, content_type):
    from nonebot_plugin_ai_groupmate.agent.graph import _invoke_model_with_idle_timeout
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import ChatGPTPlan

    def reply_user(content: str):
        """Send a message."""

    model = ChatGPTPlan("test-model").bind_tools([reply_user])
    events = [
        {"type": "response.created"},
        {"type": "response.output_item.added"},
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "function_call",
                        "name": "reply_user",
                        "namespace": "groupmate",
                        "call_id": "call_1",
                        "arguments": '{"content":"hi"}',
                    }
                ],
                "usage": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
            },
        },
    ]
    sent = _mock_stream(monkeypatch, events, reject_once=True, content_type=content_type)
    messages = [
        SystemMessage(content="context"),
        HumanMessage(
            content=[
                {"type": "text", "text": "test"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ]
        ),
    ]
    result = await _invoke_model_with_idle_timeout(
        model, messages, timeout_seconds=2, session_id="group", request_kwargs={}
    )
    assert result.tool_calls[0]["args"] == {"content": "hi"}
    assert result.usage_metadata is not None
    assert result.usage_metadata["total_tokens"] == 20
    assert len(sent) == 2
    assert sent[1].headers["authorization"] == "Bearer updated"
    assert str(sent[1].url) == "https://api.openai.com/v1/responses"
    payload = json.loads(sent[1].content)
    assert set(payload) == {"model", "store", "stream", "input", "tools"}
    assert payload["stream"]
    assert not payload["store"]
    assert payload["input"][0]["role"] == "developer"
    assert payload["input"][1]["content"][1]["type"] == "input_image"
    assert payload["tools"][0]["type"] == "namespace"
    assert payload["tools"][0]["tools"][0]["name"] == "reply_user"
    events[:] = [
        {
            "type": "response.completed",
            "response": {"output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]},
        }
    ]
    answer = await model.ainvoke([*messages, result, ToolMessage(content="sent", tool_call_id="call_1")])
    assert isinstance(answer, AIMessage)
    assert answer.text == "ok"
    follow = json.loads(sent[-1].content)["input"]
    assert follow[-2]["namespace"] == "groupmate"
    assert follow[-2]["call_id"] == follow[-1]["call_id"] == "call_1"


@pytest.mark.parametrize("ending", [None, "response.failed", "response.incomplete", "error"])
async def test_no_partial_tool_execution_or_fallback(monkeypatch, ending):
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import PlanError, ChatGPTPlan

    events: list[dict[str, object]] = [{"type": "response.function_call_arguments.delta", "delta": "{}"}]
    if ending:
        events.append(
            {
                "type": ending,
                "response": {
                    "error": {"code": "subscription_sharing_usage_limit_exceeded", "message": "private-details"}
                },
            }
        )
    requests = _mock_stream(monkeypatch, events)
    with pytest.raises(PlanError) as caught:
        await ChatGPTPlan("model").ainvoke("hello")
    assert "private-details" not in str(caught.value)
    assert len(requests) == 1


@pytest.mark.parametrize(("private", "sender"), [(True, "123"), (False, "456"), (False, "789")])
async def test_simulated_graph_uses_one_plan(monkeypatch, private, sender):
    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import simulation_plan

    monkeypatch.delenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", raising=False)
    assert simulation_plan() is None
    monkeypatch.setenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", "model")
    plan = simulation_plan()
    assert plan is not None
    original = agent.plugin_config.chat_model
    cfg = plan.config(agent.plugin_config)
    assert cfg.chat_model == "model"
    assert cfg.chat_input_cost_per_million == 0
    assert agent.plugin_config.chat_model == original
    monkeypatch.setattr(agent.plugin_config, "agent_file_tools_enabled", False)
    for name in (
        "get_user_relation_context",
        "get_group_context",
        "get_recent_relations_context",
        "relevant_context",
        "load_group_style_context",
    ):
        monkeypatch.setattr(agent, name, AsyncMock(return_value=""))
    monkeypatch.setattr(
        agent, "resolve_session_model_owner", lambda **kwargs: ("private" if private else "group", sender)
    )

    def build(model, tools, prompt, **kwargs):
        assert model is plan
        assert not kwargs["builtin_tools"]
        assert kwargs["request_kwargs_factory"]("group") == {}
        assert model.bind_tools(tools).tools
        return model

    monkeypatch.setattr(agent, "build_chat_graph", build)
    graph, _, _ = await agent.create_chat_graph(
        SimpleNamespace(commit=AsyncMock()),
        "session",
        "request",
        sender,
        "Alice",
        history=[],
        group_members=[],
        is_private=private,
        plan=plan,
    )
    assert graph is plan


async def test_replay_with_local_tools_and_no_api_key(monkeypatch):
    from evals import runner

    monkeypatch.delenv("EVAL_API_KEY", raising=False)
    args = runner.build_argument_parser().parse_args(
        ["--api-format", "chatgpt", "--model", "gpt-6.3-astra", "--reasoning-effort", "medium"]
    )
    events = [
        {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "function_call",
                        "name": "reply_user",
                        "call_id": "call_123",
                        "namespace": "groupmate",
                        "arguments": json.dumps({"content": "你好呀", "next_step": "end"}),
                    }
                ]
            },
        }
    ]
    sent = _mock_stream(monkeypatch, events)
    case = next(c for c in runner.load_dataset()["cases"] if c["id"] == "conversation_001")
    result = await runner.run_case(case, runner._create_model(args, args.model))
    assert result["error"] is None
    assert result["response_text"] == "你好呀"
    assert len(sent) == 1
    assert json.loads(sent[0].content)["reasoning"] == {"effort": "medium"}


@pytest.mark.parametrize(("override", "expected"), [(None, "low"), (" LOW ", "low"), ("high", "high")])
async def test_astra_simulation_reasoning_survives_tool_binding(monkeypatch, override, expected):
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import simulation_plan

    monkeypatch.setenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", "gpt-6.3-astra")
    if override is None:
        monkeypatch.delenv("GROUPMATE_CHATGPT_REASONING_EFFORT", raising=False)
    else:
        monkeypatch.setenv("GROUPMATE_CHATGPT_REASONING_EFFORT", override)
    plan = simulation_plan()
    assert plan is not None
    assert plan.config(ScopedConfig(chat_reasoning_effort="max")).chat_reasoning_effort == expected
    events = [{"type": "response.completed", "response": {"output": []}}]
    sent = _mock_stream(monkeypatch, events, reject_once=True)
    await plan.bind_tools([{"type": "function", "function": {"name": "finish"}}]).ainvoke("hello")
    assert len(sent) == 2
    for request in sent:
        body = json.loads(request.content)
        assert body["model"] == "gpt-6.3-astra"
        assert body["reasoning"] == {"effort": expected}


def test_nonebot_dotenv_plan_and_explicit_disable(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import chatgpt_plan

    settings = SimpleNamespace(
        groupmate_chatgpt_simulation_model="gpt-6.3-astra", groupmate_chatgpt_reasoning_effort="low"
    )
    monkeypatch.setattr(chatgpt_plan, "get_driver", lambda: SimpleNamespace(config=settings))
    monkeypatch.delenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", raising=False)
    monkeypatch.delenv("GROUPMATE_CHATGPT_REASONING_EFFORT", raising=False)
    plan = chatgpt_plan.simulation_plan()
    assert plan is not None
    assert plan.model == "gpt-6.3-astra"
    assert plan.effort == "low"
    monkeypatch.setenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", "")
    assert chatgpt_plan.simulation_plan() is None


@pytest.mark.parametrize("private", [False, True])
async def test_local_subscription_scope_for_background_jobs(monkeypatch, private):
    from nonebot_plugin_ai_groupmate import group_model_config as scoped
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import background_plan

    monkeypatch.setattr(scoped, "_active_configs", {})
    monkeypatch.setattr(scoped, "_active_private_configs", {})
    monkeypatch.setenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", "gpt-6.3-astra")
    monkeypatch.setenv("GROUPMATE_CHATGPT_REASONING_EFFORT", "low")
    cfg = ScopedConfig()
    row = SimpleNamespace(
        group_id="owner", user_id="owner", api_format="chatgpt", base_url="https://api.openai.com/v1",
        chat_model="gpt-6.3-astra", chat_multimodal=True, reply_probability=0.07,
        api_key_ciphertext="", allow_global_fallback=False, version=2,
    )
    result = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [row]))
    db = AsyncMock()
    db.execute.return_value = result
    load = scoped.load_private_model_configs if private else scoped.load_group_model_configs
    assert await load(db, AsyncMock(spec=scoped.LocalSecretCipher), cfg) == 1
    plan = background_plan("owner", is_private=private)
    assert plan is not None
    assert plan.model == row.chat_model
    assert plan.effort == "low"
    assert background_plan("owner", is_private=not private) is None
    assert background_plan("other", is_private=private) is None
    if not private:
        assert scoped.resolve_group_reply_probability("owner", cfg) == 0.07
    monkeypatch.setenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", "")
    assert background_plan("owner", is_private=private) is None
    with pytest.raises(scoped.GroupModelConfigError):
        scoped.resolve_session_chat_config(
            session_id="owner", user_id="owner", is_private=private, global_config=cfg
        )


async def test_global_plan_handles_jargon_and_respects_explicit_background_routes(monkeypatch):
    from pydantic import ValidationError

    from nonebot_plugin_ai_groupmate import group_model_config as scoped
    from nonebot_plugin_ai_groupmate.config import ScopedConfig, create_chat_llm
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import PlanError, ChatGPTPlan, background_plan
    from nonebot_plugin_ai_groupmate.agent.jargon_learning import JargonExtraction

    monkeypatch.setattr(scoped, "_active_configs", {})
    monkeypatch.setattr(scoped, "_active_private_configs", {})
    monkeypatch.setenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", "gpt-6.3-astra")
    monkeypatch.setenv("GROUPMATE_CHATGPT_REASONING_EFFORT", "low")
    cfg = ScopedConfig(chat_api_format="chatgpt", chat_model="gpt-6.3-astra")
    plan = create_chat_llm(cfg)
    assert isinstance(plan, ChatGPTPlan)
    assert plan.effort == "low"
    assert background_plan("group", is_private=False, global_config=cfg) == plan
    assert background_plan("user", is_private=True, global_config=cfg) == plan
    scoped.set_active_group_model_config(scoped.ActiveGroupModelConfig(
        group_id="group", api_format="openai", chat_model="other", chat_multimodal=False,
        base_url="https://example.org/v1", api_key="local-test",
    ))
    assert background_plan("group", is_private=False, global_config=cfg) is None
    mock = AsyncMock(return_value=AIMessage(content='{"terms":[]}'))
    monkeypatch.setattr(ChatGPTPlan, "ainvoke", mock)
    structured = plan.with_structured_output(JargonExtraction)
    result = await structured.ainvoke([HumanMessage(content="example")])
    assert result == JargonExtraction(terms=[])
    assert "source_ids" in mock.call_args.args[0][0].content
    mock.return_value = AIMessage(content='{"terms":[{"term":"invalid"}]}')
    with pytest.raises(ValidationError):
        await structured.ainvoke([HumanMessage(content="example")])
    monkeypatch.setenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", "")
    with pytest.raises(PlanError):
        create_chat_llm(cfg)


def test_personal_chat_history_isolation():
    from evals.personal_chat import Push

    a = Push.parse_line("你好\n")
    b = Push.parse_line('{"sender":"second","text":"hello"}')
    assert a.text == "你好"
    assert a.history_key == b.history_key
    assert a.history_key != Push(session="another", text="Hi").history_key
    assert a.history_key != Push(scene="private", text="Hi").history_key
    assert Push(scene="private", sender="a", text="Hi").history_key != Push(
        scene="private", sender="b", text="Hi"
    ).history_key


def test_loopback_login_and_pkce(monkeypatch, tmp_path):
    import base64
    import hashlib
    import threading
    from urllib.parse import parse_qs, urlsplit

    from nonebot_plugin_ai_groupmate import chatgpt_auth as auth

    observed = {}

    def browser(url):
        query = parse_qs(urlsplit(url).query)
        observed.update(query)

        def callback():
            httpx.get(
                query["redirect_uri"][0],
                params={"state": query["state"][0], "client_id": "client", "code": "one"},
                trust_env=False,
            )

        threading.Thread(target=callback, daemon=True).start()
        return True

    def exchange(home, client_id, grant, previous, nonce):
        assert home == tmp_path
        assert client_id == "client"
        assert observed["nonce"] == [nonce]
        assert observed["redirect_uri"] == [grant["redirect_uri"]]
        expected = (
            base64.urlsafe_b64encode(hashlib.sha256(grant["code_verifier"].encode()).digest()).decode().rstrip("=")
        )
        assert observed["code_challenge"] == [expected]

    monkeypatch.setattr(auth.webbrowser, "open", browser)
    monkeypatch.setattr(auth, "_exchange", exchange)
    auth.login(tmp_path, 0, False)
    assert observed["client_id"] == [auth.DYNAMIC_CLIENT]
    assert observed["ext_agent_host_id"][0].startswith("urn:uuid:")
    assert observed["ext_agent_host_id"] == [json.loads((tmp_path / "host.json").read_text())["id"]]
