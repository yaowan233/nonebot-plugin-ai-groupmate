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
MIN_OPENING_PAUSE = 30
MAX_OPENING_PAUSE = 24 * 3600


@dataclass
class OpeningWindow:
    """Keep a day's timing evidence without retaining a speaker, an adapter event or its payload."""

    last_activity: float
    generation: int
    messages: int = 0
    reviewed_opening: str = ""
    reviewed_until: float = 0
    reviewed_shares: set[tuple[str, bool, bool]] = field(default_factory=set)
    reconsider_at: float = 0

    def review_key(self, revision: str, deferred: bool, gap: float) -> tuple[str, bool, bool]:
        # Declining a quick reply says nothing about starting independently later.
        return revision, deferred, gap < OPENING_PAUSE


@dataclass
class _Watch(Generic[T]):
    payload: T
    due: float
    last_activity: float
    messages: int = 0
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
        self.windows: OrderedDict[GroupKey, OpeningWindow] = OrderedDict()
        self._generation = 0
        self.next_wake = 0.0
        self.next_discovery = 0.0

    def clear(self) -> None:
        self.watches.clear()
        self.windows.clear()
        self.next_wake = 0.0
        self.next_discovery = 0.0

    def participated(self, key: GroupKey) -> None:
        self.windows.pop(key, None)
        watch = self.watches.get(key)
        if watch is not None:
            watch.due = self.clock() + self.delay()
            watch.messages = 0

    def in_lull(self, key: GroupKey, generation: int | None = None) -> bool:
        """Check freshness again at the transport boundary, including during slow model calls."""
        window = self.windows.get(key)
        now = self.clock()
        if not window or now < window.reconsider_at or generation is not None and generation != window.generation:
            return False
        gap = now - window.last_activity
        return (MIN_OPENING_PAUSE <= gap <= MAX_OPENING_PAUSE
                and (window.messages >= 3 or gap > RECENT_ACTIVITY_SECONDS))

    def interrupted(self, key: GroupKey) -> None:
        # A directed exchange is not material for starting an unrelated topic.
        self.windows.pop(key, None)

    def note_activity(self, key: GroupKey) -> None:
        """Media can change the rhythm without starting a text observation or retaining an event."""
        watch = self.watches.get(key)
        if watch and watch.paused:
            return
        now = self.clock()
        previous = self.windows.pop(key, None)
        self._generation += 1
        count = previous.messages if previous and now - previous.last_activity <= RECENT_ACTIVITY_SECONDS else 0
        self.windows[key] = OpeningWindow(
            now, self._generation, min(3, count + 1),
            reviewed_opening=previous.reviewed_opening if previous and now < previous.reviewed_until else "",
            reviewed_until=previous.reviewed_until if previous else 0,
        )
        if len(self.windows) > 256:
            self.windows.popitem(last=False)

    def note(self, key: GroupKey, payload: T, *, addressed: bool = False, disengaged: bool = False) -> None:
        now = self.clock()
        watch = self.watches.pop(key, None)
        if watch is None or now - watch.last_activity > 21600:
            watch = _Watch(payload, now + self.delay(), now)
        watch.payload = payload
        watch.last_activity = now
        if addressed or disengaged:
            self.interrupted(key)
            watch.paused = disengaged
            if disengaged:
                watch.discovery_due = None
            watch.due = now + self.delay()
            watch.messages = 0
        elif not watch.paused:
            self.note_activity(key)
            watch.messages = min(MIN_NEW_MESSAGES, watch.messages + 1)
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
        for key, window in list(self.windows.items()):
            if now - window.last_activity > MAX_OPENING_PAUSE:
                self.windows.pop(key)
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
