"""Compatibility for late WebSocket replies in nonebot-adapter-onebot 2.4.6."""

from typing import Any
from functools import wraps
from importlib.metadata import PackageNotFoundError, version

from nonebot import get_adapters


def guard_onebot_results() -> bool:
    """Protect only the registered V11 store, leaving other adapters and versions alone."""
    adapter = get_adapters().get("OneBot V11")
    if adapter is None:
        return False
    try:
        if version("nonebot-adapter-onebot") != "2.4.6":
            return False
    except PackageNotFoundError:
        return False

    from nonebot.adapters.onebot.v11 import Adapter
    from nonebot.adapters.onebot.store import ResultStore

    if not isinstance(adapter, Adapter):
        return False
    store = adapter._result_store
    if type(store) is not ResultStore or "add_result" in vars(store):
        return False
    original = store.add_result

    @wraps(original)
    def add_result(result: dict[str, Any]) -> None:
        # fetch() removes its waiter in finally. A cancelled or fulfilled waiter
        # can still be present when the next frame arrives on the same loop.
        echo = result.get("echo")
        if isinstance(echo, str) and echo.isdecimal():
            waiter = store._futures.get(int(echo))
            if waiter is not None and waiter.done():
                return
        original(result)

    store.add_result = add_result
    return True
