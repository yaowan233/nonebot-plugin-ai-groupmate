"""Occasional group observation scheduled from local message events."""

import time
import random
from typing import Generic, TypeVar
from collections import OrderedDict
from dataclasses import field, dataclass
from collections.abc import Callable

T = TypeVar("T")
GroupKey = tuple[str, str]
MIN_NEW_MESSAGES = 10
FRESH_SECONDS = 120
RECENT_ACTIVITY_SECONDS = 900
RECENT_PARTICIPATION_SECONDS = 900
DISCOVERY_DELAY = 1800
DISCOVERY_INTERVAL = 4 * 3600
GLOBAL_DISCOVERY_INTERVAL = 900
OPENING_PAUSE = 90


@dataclass
class _Watch(Generic[T]):
    payload: T
    due: float
    last_activity: float
    messages: int = 0
    opening_messages: int = 0
    reviewed_opening: str = ""
    reviewed_shares: set[str] = field(default_factory=set)
    paused: bool = False
    discovery_due: float | None = None
    discovery_after: float = 0.0


class ObservationSchedule(Generic[T]):
    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        delay: Callable[[], float] = lambda: random.uniform(900, 1800),
    ):
        self.clock = clock
        self.delay = delay
        self.watches: OrderedDict[GroupKey, _Watch[T]] = OrderedDict()
        self.next_wake = 0.0
        self.next_discovery = 0.0

    def clear(self) -> None:
        self.watches.clear()
        self.next_wake = 0.0
        self.next_discovery = 0.0

    def participated(self, key: GroupKey) -> None:
        watch = self.watches.get(key)
        if watch is not None:
            watch.due = self.clock() + self.delay()
            watch.messages = 0

    def in_lull(self, key: GroupKey) -> bool:
        """A short pause after some conversation, not a busy exchange or a dormant room."""
        watch = self.watches.get(key)
        return (watch is not None and not watch.paused and min(watch.messages, watch.opening_messages) >= 3
                and OPENING_PAUSE <= self.clock() - watch.last_activity <= RECENT_ACTIVITY_SECONDS)

    def interrupted(self, key: GroupKey) -> None:
        # A directed exchange is not material for starting an unrelated topic.
        watch = self.watches.get(key)
        if watch:
            watch.opening_messages = 0

    def note(self, key: GroupKey, payload: T, *, addressed: bool = False, disengaged: bool = False) -> None:
        now = self.clock()
        watch = self.watches.pop(key, None)
        if watch is None or now - watch.last_activity > 21600:
            watch = _Watch(payload, now + self.delay(), now)
        watch.payload = payload
        if now - watch.last_activity > RECENT_ACTIVITY_SECONDS:
            watch.opening_messages = 0
        watch.last_activity = now
        if addressed or disengaged:
            watch.paused = disengaged
            if disengaged:
                watch.discovery_due = None
            watch.due = now + self.delay()
            watch.messages = 0
        elif not watch.paused:
            watch.reviewed_shares.clear()
            watch.messages = min(MIN_NEW_MESSAGES, watch.messages + 1)
            watch.opening_messages = min(3, watch.opening_messages + 1)
            if watch.discovery_due is None:
                watch.discovery_due = max(now + DISCOVERY_DELAY, watch.discovery_after)
        self.watches[key] = watch
        while len(self.watches) > 256:
            self.watches.popitem(last=False)

    def take_discovery(self, allowed: Callable[[GroupKey], bool]) -> GroupKey | None:
        """Spend one private look per batch, independent of thresholds for speaking."""
        now = self.clock()
        if now < self.next_discovery:
            return None
        pending = sorted((w.discovery_due, key) for key, w in self.watches.items()
                         if w.discovery_due is not None and w.discovery_due <= now and not w.paused
                         and now - w.last_activity <= 21600)
        for _, key in pending:
            if not allowed(key):
                continue
            watch = self.watches[key]
            watch.discovery_after = now + DISCOVERY_INTERVAL
            watch.discovery_due = None
            self.next_discovery = now + GLOBAL_DISCOVERY_INTERVAL
            return key
        return None

    def take_due(self, allowed: Callable[[GroupKey], bool]) -> T | None:
        now = self.clock()
        for key, watch in list(self.watches.items()):
            if now - watch.last_activity > 21600:
                self.watches.pop(key)
        if now < self.next_wake:
            return None
        # The LRU order is useful for eviction, but puts the quietest group first.
        candidates = [
            (key, watch) for key, watch in self.watches.items()
            if not watch.paused and watch.due <= now and watch.messages >= MIN_NEW_MESSAGES
            and now - watch.last_activity <= RECENT_ACTIVITY_SECONDS
        ]

        def priority(item: tuple[GroupKey, _Watch[T]]) -> tuple[int, float]:
            watch = item[1]
            age = now - watch.last_activity
            return (0, watch.due) if age <= FRESH_SECONDS else (1, age)

        for key, watch in sorted(candidates, key=priority):
            # Declining or skipping a look also consumes the opportunity. Neither
            # timer ticks nor silence can repeatedly start model calls.
            watch.due = now + self.delay()
            watch.messages = 0
            if not allowed(key):
                continue
            self.next_wake = now + 300
            return watch.payload
        return None
