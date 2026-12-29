"""Keep a slow optional reply decision out of the way of subsequent turns."""

import time
import asyncio
from typing import Any

from nonebot.log import logger


class GateCooling(Exception):
    """The shared Flash endpoint is unavailable. No request was issued."""


def status_code(error: Exception) -> int | None:
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def transient_failure(error: str, status: int | None) -> bool:
    if status is not None:
        return status in (408, 429) or status >= 500
    return error in {
        "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "ConnectError",
        "ReadError", "RemoteProtocolError", "TimeoutError", "APITimeoutError", "APIConnectionError",
        "RateLimitError", "InternalServerError", "GateCooling",
    }


class FlashGate:
    """One instance per configured decision client. Only the transport runs in a child task."""

    def __init__(self, model: Any, timeout: float):
        self.model = model
        self.timeout = timeout
        self._failures = 0
        self._retry_at = 0.0
        self._probing = False
        self._generation = 0
        self._cancelling: set[asyncio.Task] = set()

    def _discard(self, task: asyncio.Task) -> None:
        self._cancelling.discard(task)
        if not task.cancelled():
            task.exception()  # A late response or exception must never become a turn decision.

    async def _invoke(self, messages: list, **kwargs: Any) -> Any:
        task = asyncio.create_task(self.model.ainvoke(messages, **kwargs))
        try:
            done, _ = await asyncio.wait({task}, timeout=self.timeout)
            if not done:
                raise TimeoutError("Flash reply decision deadline exceeded")
            return task.result()
        finally:
            # wait_for would keep the worker occupied until the HTTP client acknowledges cancellation.
            if not task.done():
                self._cancelling.add(task)
                task.cancel()
            task.add_done_callback(self._discard)

    async def ainvoke(self, messages: list, **kwargs: Any) -> Any:
        if self._probing or time.monotonic() < self._retry_at or len(self._cancelling) >= 4:
            raise GateCooling
        generation = self._generation
        probe = bool(self._retry_at)
        self._probing = probe
        try:
            result = await self._invoke(messages, **kwargs)
        except Exception as error:
            if generation == self._generation and transient_failure(type(error).__name__, status_code(error)):
                self._failures += 1
                if self._failures >= 2:
                    self._generation += 1
                    self._retry_at = time.monotonic() + 15
                    logger.warning(f"接话判断暂缓 15 秒 error_type={type(error).__name__}")
            raise
        else:
            if generation == self._generation:
                self._failures = 0
                self._retry_at = 0.0
                if probe:
                    logger.info("接话判断已恢复")
            return result
        finally:
            if probe:
                self._probing = False
