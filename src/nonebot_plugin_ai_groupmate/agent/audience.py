"""Conservative, room-local exclusions for evidence of human interest."""

import re
from datetime import datetime, timedelta
from collections import defaultdict
from collections.abc import Sequence

from nonebot import get_bots
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..model import StructuredMessage
from ..runtime_config import get_runtime_config


def known_accounts(bot_id: str) -> set[str]:
    return {bot_id, *get_bots(), *get_runtime_config().initiative_bot_ids}


def likely_automated(rows: Sequence[StructuredMessage]) -> set[str]:
    """Only discount patterns across independent events. Never trust nicknames or claims."""
    by_id = {m.platform_id: m for m in rows}
    receipts: dict[str, set[tuple[str, str]]] = defaultdict(set)
    templates: dict[tuple[str, str], set[str]] = defaultdict(set)
    previous = None
    for row in rows:
        text = "".join(str(p.get("text", "")) for p in row.parts if p.get("type") == "text").strip()
        targets = {str(p.get("target")) for p in row.parts if p.get("type") == "mention"}
        source = by_id.get(row.reply_to_id) if row.reply_to_id else previous
        if (source and source.sender_id != row.sender_id and (row.reply_to_id or source.sender_id in targets)
                and timedelta() <= row.created_at - source.created_at <= timedelta(seconds=8)):
            request = "".join(str(p.get("text", "")) for p in source.parts if p.get("type") == "text").strip()
            if request.startswith(("/", "!", "！", "#", "\\")):
                receipts[row.sender_id].add((source.sender_id, source.platform_id))
        # Repeated multi-line templates with changing values are weak evidence of
        # a conversation even when the platform reports the service as a user.
        if len(text) >= 32 and text.count("\n") >= 2 and re.search(r"\d", text):
            templates[row.sender_id, re.sub(r"\d+", "#", text)].add(text)
        previous = row
    return ({who for who, events in receipts.items() if len(events) >= 3 and len({s for s, _ in events}) >= 2}
            | {who for (who, _), values in templates.items() if len(values) >= 3})


async def excluded_senders(db: AsyncSession, key: tuple[str, str], platform: str, now: datetime) -> set[str]:
    m = StructuredMessage
    known = known_accounts(key[0])
    rows = await db.scalars(select(m).where(
        m.bot_id == key[0], m.session_id == key[1], m.platform == platform, m.scope == "group",
        m.sender_kind == "user", m.sender_id.not_in(known),
        m.created_at <= now, m.created_at > now - timedelta(days=7),
    ).order_by(m.created_at.desc(), m.id.desc()).limit(160))
    return known | likely_automated(list(reversed(rows.all())))
