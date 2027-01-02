"""Bounded prefetch for a single search. Downloading a candidate does not select it."""
import re
import asyncio
from typing import Literal, TypeVar
from collections.abc import Awaitable, Callable

import httpx
from nonebot.log import logger

from .web_fetch import ImageTransfer, image_transfer

T = TypeVar("T")
MAX_IMAGE_RESULTS = 5
# Leave time for the tool to return usable results within the normal 30s tool timeout.
BATCH_SECONDS = 23.0


async def _load(url: str, load: Callable[[str], Awaitable[T]], deadline: float, source: str, rank: int) -> T | None:
    clock = asyncio.get_running_loop().time
    started = clock()
    transfer = ImageTransfer()
    token = image_transfer.set(transfer)
    outcome = "cancelled"
    try:
        result = await asyncio.wait_for(load(url), max(0, deadline - started))
        outcome = "ok"
        return result
    except Exception as error:
        # The public downloader wraps network errors, and preview decoders may
        # wrap those again. Keep the type only, never log a URL or exception text.
        outcome = type(error).__name__
        cause = error
        for _ in range(3):
            if not isinstance(cause, ValueError) or cause.__context__ is None:
                break
            cause = cause.__context__
        if isinstance(cause, (httpx.HTTPError, OSError)):
            outcome = type(cause).__name__
        if transfer.stage == "connect" and isinstance(cause, (httpx.ReadError, httpx.ReadTimeout)):
            transfer.stage = "headers"
        return None
    finally:
        image_transfer.reset(token)
        host = transfer.host if re.fullmatch(r"[a-zA-Z0-9.-]{1,245}\.[a-zA-Z]{2,24}", transfer.host) else "-"
        logger.info(f"[ImageDownload] source={source} rank={rank} host={host} stage={transfer.stage} "
                    f"http={transfer.status or '-'} result={outcome} elapsed_ms={int(1000 * (clock() - started))}")


async def ranked_images(
    urls: list[str], load: Callable[[str], Awaitable[T]], *, active: Callable[[], Awaitable[bool]],
    source: Literal["chat", "browse"], count: int = 1, parallel: int = 2,
    attempts: list[str] | None = None,
) -> dict[str, T]:
    """Return decodable images by preference, even when a lower-ranked URL finishes first."""
    order = list(dict.fromkeys(urls))[:MAX_IMAGE_RESULTS]
    used = [] if attempts is None else attempts
    clock = asyncio.get_running_loop().time
    deadline = clock() + BATCH_SECONDS
    pending: dict[asyncio.Task[T | None], int] = {}
    ready: dict[int, T] = {}
    index = 0
    try:
        while True:
            if not await active():
                return {}
            if len(ready) >= count:
                last = sorted(ready)[count - 1]
                if not any(i < last for i in pending.values()):
                    break
            else:
                # Prefetch one spare for a single preferred image. A two-image
                # comparison only needs replacements after an actual failure.
                slots = min(parallel, max(parallel, count) - len(ready))
                while (len(pending) < slots and index < len(order)
                       and len(used) < MAX_IMAGE_RESULTS and clock() < deadline):
                    # Reserve synchronously before yielding to another search in the same comparison.
                    used.append(order[index])
                    task = asyncio.create_task(_load(order[index], load, deadline, source, index + 1))
                    pending[task] = index
                    index += 1
            if not pending:
                break
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                position = pending.pop(task)
                if (value := task.result()) is not None:
                    ready[position] = value
        return {order[i]: ready[i] for i in sorted(ready)[:count]}
    finally:
        # The caller may expire, be cancelled by the agent or have enough images.
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
