"""Identify a group delivery independently of which account received it."""

import time
from typing import Any, NamedTuple
from datetime import timedelta
from collections import OrderedDict

from .message_metadata import is_reliable_platform_id

DELIVERY_WINDOW = timedelta(minutes=3)
DeliveryKey = tuple[str, str, str]


class DeliveryKeys(NamedTuple):
    sequence: DeliveryKey | None
    message: DeliveryKey | None

    def matches(self, other: "DeliveryKeys") -> bool:
        if self.sequence and other.sequence:
            return self.sequence == other.sequence
        return self.message is not None and self.message == other.message


def delivery_keys(platform: str, group: str, event: Any, message_id: str | None) -> DeliveryKeys | None:
    """Prefer the group sequence. Keep the ID for adapters omitting it on one copy."""
    sequence = message = None
    seq = str(getattr(event, "message_seq", "")).strip()
    if seq.isascii() and seq.isdigit() and len(seq) <= 20 and seq.strip("0"):
        sequence = (platform, group, f"seq:{seq.lstrip('0')}")
    if message_id and len(message_id) <= 255 and is_reliable_platform_id(message_id):
        message = (platform, group, f"id:{message_id.strip()}")
    return DeliveryKeys(sequence, message) if sequence or message else None


class RecentGroupDeliveries:
    """Access under the group ingestion lock. Never retain bodies or attachments."""

    def __init__(self) -> None:
        self._recent: OrderedDict[DeliveryKey, tuple[float, DeliveryKeys]] = OrderedDict()

    def find(self, keys: DeliveryKeys) -> DeliveryKeys | None:
        now = time.monotonic()
        for key in keys:
            if key and (entry := self._recent.get(key)) and entry[0] > now:
                return entry[1]
        return None

    def remember(self, keys: DeliveryKeys) -> None:
        now = time.monotonic()
        entry = (now + DELIVERY_WINDOW.total_seconds(), keys)
        for key in keys:
            if key:
                self._recent[key] = entry
                self._recent.move_to_end(key)
        while self._recent and (len(self._recent) > 32768 or next(iter(self._recent.values()))[0] <= now):
            self._recent.popitem(last=False)
