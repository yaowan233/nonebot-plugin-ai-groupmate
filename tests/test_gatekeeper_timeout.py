import asyncio
from uuid import uuid4
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage


async def test_slow_decision_cannot_hold_next_group_turn(monkeypatch):
    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.group_reply_scheduler import GroupReplyScheduler

    group = uuid4().hex
    started, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cancelled, late = asyncio.Event(), asyncio.Event()
    on_action = Mock()
    failures = []
    results = []

    async def hang(*args, **kwargs):
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            # Simulate an HTTP stack that takes time to finish closing the connection.
            cancelled.set()
            await release.wait()
        late.set()
        return AIMessage(content='{"intent":"followup"}')

    monkeypatch.setattr(agent.plugin_config, "gatekeeper_provider", "flash")
    monkeypatch.setattr(agent.plugin_config, "gatekeeper_timeout_seconds", 0.05)
    agent.get_gatekeeper_model.cache_clear()
    monkeypatch.setattr(agent, "create_chat_openai", lambda *a, **kw: SimpleNamespace(ainvoke=hang))

    async def execute(request):
        if request.request_id == "first":
            results.append(await agent.check_if_should_reply(
                "", "maybe", "bot", turn_context="{}", on_action=on_action,
                on_failure=lambda error, status: failures.append(error),
            ))
        else:
            results.append("next")
            finished.set()

    scheduler = GroupReplyScheduler(execute, lambda: 1)
    try:
        for name in ("first", "second"):
            request = SimpleNamespace(request_id=name, is_tome=name == "second", is_continuous=True)
            assert await scheduler.enqueue(group, cast(Any, request))
            if name == "first":
                await asyncio.wait_for(started.wait(), 1)
        await asyncio.wait_for(finished.wait(), 1)
        assert results == [False, "next"]
        assert failures == ["TimeoutError"]
        assert cancelled.is_set()
        assert not late.is_set()
    finally:
        release.set()
        await asyncio.wait_for(late.wait(), 1)
        await asyncio.sleep(0)
        agent.get_gatekeeper_model.cache_clear()
    on_action.assert_not_called()


async def test_gate_client_has_its_own_deadline_and_no_retries(monkeypatch):
    from nonebot_plugin_ai_groupmate import agent

    factory = Mock()
    monkeypatch.setattr(agent, "create_chat_openai", factory)
    monkeypatch.setattr(agent.plugin_config, "gatekeeper_timeout_seconds", 2.5)
    agent.get_gatekeeper_model.cache_clear()
    agent.get_flash_model.cache_clear()
    try:
        gate = agent.get_gatekeeper_model()
        assert gate.timeout == 2.5
        factory.assert_called_once_with(agent.plugin_config, "flash", max_retries=0, request_timeout=2.5)
        assert gate is agent.get_gatekeeper_model()
        agent.get_flash_model()
        factory.assert_called_with(agent.plugin_config, "flash")
    finally:
        agent.get_gatekeeper_model.cache_clear()
        agent.get_flash_model.cache_clear()


async def test_shared_outage_skips_requests_and_only_one_turn_probes(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import flash_gate

    clock = SimpleNamespace(now=100)
    monkeypatch.setattr(flash_gate, "time", SimpleNamespace(monotonic=lambda: clock.now))
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def endpoint(messages):
        calls.append(messages)
        if len(calls) <= 2:
            raise TimeoutError
        started.set()
        await release.wait()
        return "ok"

    gate = flash_gate.FlashGate(SimpleNamespace(ainvoke=endpoint), 1)
    for n in range(2):
        with pytest.raises(TimeoutError):
            await gate.ainvoke([n])
    clock.now += 14
    with pytest.raises(flash_gate.GateCooling):
        await gate.ainvoke(["during outage"])
    clock.now += 1
    probe = asyncio.create_task(gate.ainvoke(["probe"]))
    await asyncio.wait_for(started.wait(), 1)
    try:
        with pytest.raises(flash_gate.GateCooling):
            await gate.ainvoke(["during probe"])
    finally:
        release.set()
    assert await probe == "ok"
    assert await gate.ainvoke(["next"]) == "ok"
    assert calls == [[0], [1], ["probe"], ["next"]]


async def test_cancelling_a_worker_is_not_a_negative_decision_or_an_outage():
    from nonebot_plugin_ai_groupmate.agent.flash_gate import FlashGate

    started, closed = asyncio.Event(), asyncio.Event()

    async def endpoint(messages):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    gate = FlashGate(SimpleNamespace(ainvoke=endpoint), 5)
    for _ in range(3):
        started.clear()
        closed.clear()
        request = asyncio.create_task(gate.ainvoke([]))
        await asyncio.wait_for(started.wait(), 1)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await asyncio.wait_for(closed.wait(), 1)


@pytest.mark.parametrize(("error", "status", "allowed"), [
    ("APITimeoutError", None, True), ("APIConnectionError", None, True),
    ("GateCooling", None, True), ("APIStatusError", 429, True), ("APIStatusError", 503, True),
    ("BadRequestError", 400, False), ("AuthenticationError", 401, False),
    ("PermissionDeniedError", 403, False), ("ValueError", None, False),
])
def test_failure_only_allows_an_unambiguous_one_to_one_followup(error, status, allowed):
    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.agent.turn_context import TurnHistoryResolver

    request = SimpleNamespace(session=SimpleNamespace(self_id="bot"), event=None, mentioned_user_ids=(),
                              proactive_observation=False, proactive_meme_only=False, proactive_reaction_only=False, reply_to_id=None)
    history = [SimpleNamespace(content_type="bot", content="id: 99\nanswer", msg_id=1, user_id="bot")]

    def fallback(*, direct=True, signal=False):
        return plugin._can_continue_after_gate_failure([(error, status)], direct, signal, cast(Any, request),
                                                        cast(Any, history), TurnHistoryResolver())

    assert fallback() is allowed
    assert not fallback(direct=False)
    assert not fallback(signal=True)
    request.mentioned_user_ids = ("another",)
    assert not fallback()
    request.mentioned_user_ids = ()
    request.reply_to_id = "other"
    assert not fallback()
    request.reply_to_id = "99"
    assert fallback() is allowed
    request.proactive_observation = True
    assert not fallback()


async def test_timeout_and_late_success_do_not_break_recovery(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import flash_gate

    clock = SimpleNamespace(now=1)
    monkeypatch.setattr(flash_gate, "time", SimpleNamespace(monotonic=lambda: clock.now))
    slow_started, allow_slow = asyncio.Event(), asyncio.Event()

    async def endpoint(messages):
        if messages:
            slow_started.set()
            await allow_slow.wait()
            return True
        raise TimeoutError

    gate = flash_gate.FlashGate(SimpleNamespace(ainvoke=endpoint), 2)
    earlier = asyncio.create_task(gate.ainvoke(["in flight"]))
    await asyncio.wait_for(slow_started.wait(), 1)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            await gate.ainvoke([])
    allow_slow.set()
    assert await earlier
    with pytest.raises(flash_gate.GateCooling):
        await gate.ainvoke([])
    clock.now += 15
    with pytest.raises(TimeoutError):
        await gate.ainvoke([])
    with pytest.raises(flash_gate.GateCooling):
        await gate.ainvoke([])
