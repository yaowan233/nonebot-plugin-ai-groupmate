"""Coordinate high-frequency database scans while PostgreSQL refuses connections."""

from time import monotonic
from functools import wraps
from collections.abc import Callable, Awaitable

from nonebot import logger
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError
from nonebot_plugin_orm import get_session

Poll = Callable[[], Awaitable[None]]


def _cannot_connect_now(error: BaseException) -> bool:
    # SQLAlchemy's asyncpg adapter may expose the SQLSTATE on the translated
    # error or only on the driver exception it was raised from.
    seen: set[int] = set()
    while id(error) not in seen:
        seen.add(id(error))
        code = getattr(error, "sqlstate", None) or getattr(error, "pgcode", None)
        if code:
            return code == "57P03"
        cause = error.orig if isinstance(error, DBAPIError) else error.__cause__
        if not isinstance(cause, BaseException):
            break
        error = cause
    return False


class PollRecovery:
    def __init__(self) -> None:
        self.started = 0.0
        self.delay = 0
        self.retry_at = 0.0
        self.checking = False
        self.reported = False

    def defer(self) -> None:
        now = monotonic()
        if self.delay and now < self.retry_at:
            return  # Another scan hit the same outage concurrently.
        if not self.delay:
            self.started = now
            self.delay = 3
            self.reported = False
            logger.warning("PostgreSQL 暂不接受连接 (57P03)，暂停后台扫描，3 秒后检查")
        else:
            self.delay = min(30, self.delay * 2)
            if not self.reported and now - self.started >= 60:
                self.reported = True
                logger.error("PostgreSQL 已超过 1 分钟无法接受连接 (57P03)，后台扫描仍在等待恢复")
        self.retry_at = now + self.delay

    async def ready(self) -> bool:
        if not self.delay:
            return True
        if self.checking or monotonic() < self.retry_at:
            return False
        # Probe once across all scans. A disabled/no-op scan cannot prove that
        # the database is available, and we must never replay a partial job.
        self.checking = True
        try:
            async with get_session() as session:
                await session.execute(select(1))
        except Exception as exc:
            if _cannot_connect_now(exc):
                self.defer()
            else:
                self.delay = 0
                logger.exception("PostgreSQL 连接检查失败，将在下次扫描重试")
            return False
        finally:
            self.checking = False
        self.delay = 0
        logger.info("PostgreSQL 已接受连接，恢复后台扫描")
        return True


_recovery = PollRecovery()


def guard_database_poll(failure: str) -> Callable[[Poll], Poll]:
    def decorate(poll: Poll) -> Poll:
        @wraps(poll)
        async def guarded() -> None:
            if not await _recovery.ready():
                return
            try:
                await poll()
            except Exception as exc:
                if _cannot_connect_now(exc):
                    _recovery.defer()
                else:
                    logger.exception(failure)

        return guarded

    return decorate
