import json
import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, AsyncMock

import pytest
from nonebot import get_adapter
from nonebot.exception import WebSocketClosed
from nonebot.adapters.onebot.v11 import Adapter
from nonebot.adapters.onebot.store import ResultStore


def response(seq: int, value: str) -> dict[str, Any]:
    return {"status": "ok", "retcode": 0, "echo": str(seq), "data": {"value": value}}


def test_only_the_registered_v11_store_is_guarded_once(monkeypatch):
    from nonebot_plugin_ai_groupmate import onebot_results

    store = ResultStore()
    monkeypatch.setattr(Adapter, "_result_store", store)
    monkeypatch.setattr(onebot_results, "version", lambda _: "2.4.6")
    assert onebot_results.guard_onebot_results()
    guarded = store.add_result
    assert not onebot_results.guard_onebot_results()
    assert store.add_result is guarded
    assert "add_result" not in vars(ResultStore())

    other = ResultStore()
    monkeypatch.setattr(Adapter, "_result_store", other)
    monkeypatch.setattr(onebot_results, "version", lambda _: "2.5.0")
    assert not onebot_results.guard_onebot_results()
    assert "add_result" not in vars(other)

    monkeypatch.setattr(onebot_results, "get_adapters", lambda: {})
    monkeypatch.setattr(onebot_results, "version", Mock(side_effect=AssertionError("should not require OneBot")))
    assert not onebot_results.guard_onebot_results()


def test_unrelated_errors_are_not_suppressed(monkeypatch):
    from nonebot_plugin_ai_groupmate import onebot_results

    store = ResultStore()
    monkeypatch.setattr(Adapter, "_result_store", store)
    monkeypatch.setattr(onebot_results, "version", lambda _: "2.4.6")
    monkeypatch.setattr(ResultStore, "add_result", Mock(side_effect=asyncio.InvalidStateError("unrelated")))
    assert onebot_results.guard_onebot_results()
    with pytest.raises(asyncio.InvalidStateError, match="unrelated"):
        Adapter.json_to_event(response(123, "unknown"))


@pytest.mark.parametrize("cancelled", [True, False], ids=["cancelled", "duplicate"])
async def test_late_result_keeps_onebot_socket_alive_for_next_request(monkeypatch, cancelled):
    adapter = get_adapter(Adapter)
    store = Adapter._result_store
    first, second = store.get_seq(), store.get_seq()
    waiting = [asyncio.create_task(store.fetch(seq, 5)) for seq in (first, second)]
    try:
        await asyncio.sleep(0)
        # This is the interval before fetch() gets another turn to remove its entry.
        if cancelled:
            store._futures[first].cancel()
        else:
            Adapter.json_to_event(response(first, "original"))

        # Only the socket is simulated. Use the real frame parser and result store.
        monkeypatch.setattr(adapter, "_check_access_token", lambda request: None)
        monkeypatch.setattr(adapter, "bot_connect", Mock())
        monkeypatch.setattr(adapter, "bot_disconnect", Mock())
        socket: Any = SimpleNamespace(
            request=SimpleNamespace(headers={"x-self-id": "1729"}),
            accept=AsyncMock(), close=AsyncMock(),
            receive=AsyncMock(side_effect=[
                json.dumps(response(first, "stale")),
                json.dumps(response(second, "current")),
                WebSocketClosed(1000),
            ]),
        )
        await adapter._handle_ws(socket)
        assert socket.receive.await_count == 3
        assert store._futures[second].result() == response(second, "current")
        results = await asyncio.gather(*waiting, return_exceptions=True)
        if cancelled:
            assert isinstance(results[0], asyncio.CancelledError)
        else:
            assert results[0] == response(first, "original")
        assert results[1] == response(second, "current")
        assert first not in store._futures
        assert second not in store._futures
    finally:
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)
