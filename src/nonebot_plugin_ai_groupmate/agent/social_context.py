"""Collect a bounded view of a person's verified connections to this Bot."""

import asyncio
from typing import Any
from datetime import datetime, timedelta

from sqlalchemy import select
from nonebot.adapters import Bot
from nonebot_plugin_orm import get_session
from nonebot_plugin_uninfo import SceneType, QryItrface

from ..model import Initiative, UserRelation, StructuredMessage
from .initiative import chat_note_filter
from ..runtime_config import get_runtime_config
from ..scheduled_tasks import utcnow
from ..structured_message import adapter_name


async def _shared_groups(interface: QryItrface | None, actor: str, preferred: list[str]) -> dict[str, str]:
    if not interface:
        return {}
    try:
        scenes = await asyncio.wait_for(interface.get_scenes(SceneType.GROUP), timeout=4)
    except Exception:
        return {}
    groups = {str(s.id): (s.name or "")[:40] for s in scenes}
    candidates = list(dict.fromkeys([key for key in preferred if key in groups] + list(groups)))[:6]

    async def verified(group: str) -> bool:
        try:
            member = await asyncio.wait_for(interface.get_member(SceneType.GROUP, group, actor), timeout=4)
            return member is not None and str(member.id) == actor
        except Exception:
            return False

    valid = await asyncio.gather(*(verified(group) for group in candidates))
    return {group: groups[group] for group, ok in zip(candidates, valid) if ok}


async def relationship_context(bot: Bot, actor: str, interface: QryItrface | None) -> dict[str, Any]:
    """No private chat, unrelated members' speech, task notes or foreign account histories."""
    bot_id = str(bot.self_id)
    async with get_session() as db:
        messages = (await db.scalars(select(StructuredMessage).where(
            StructuredMessage.platform == adapter_name(bot), StructuredMessage.bot_id == bot_id,
            StructuredMessage.scope == "group", StructuredMessage.sender_kind == "user",
            StructuredMessage.sender_id == actor, StructuredMessage.created_at >= datetime.now() - timedelta(days=30),
        ).order_by(StructuredMessage.created_at.desc()).limit(24))).all()
        notes = (await db.scalars(select(Initiative).where(
            Initiative.bot_id == bot_id, Initiative.peer == actor, Initiative.expires_at > utcnow(),
            *chat_note_filter(),
        ).order_by(Initiative.updated_at.desc()).limit(8))).all() if get_runtime_config().initiative_enabled else []
        db.expunge_all()

    shared = await _shared_groups(interface, actor, [n.session_id for n in notes] + [m.session_id for m in messages])
    if not shared:
        return {"已核实共同群": [], "说明": "未核实到共同群。查询范围有限，不能断定没有交集。"}
    history = [m for m in messages if m.session_id in shared]
    own = [n for n in notes if n.session_id in shared]
    context: dict[str, Any] = {
        "已核实共同群": list(shared.values()),
        "近期对方在共同群的发言样本": [
            {"内容": "".join(str(p.get("text", "")) for p in m.parts if p.get("type") == "text")[:100],
             "提及自己": any(p.get("type") == "mention" and str(p.get("target")) == bot_id for p in m.parts)}
            for m in history[:4]
        ],
        "自己和对方有关的想法（主观）": [{"类别": n.kind, "内容": n.thought[:140]} for n in own[:3]],
    }
    if history or own:
        async with get_session() as db:
            relation = await db.scalar(select(UserRelation).where(UserRelation.user_id == actor)
                                       .order_by(UserRelation.updated_at.desc()).limit(1))
            if relation is not None:
                context["过去的印象（可能已变化）"] = relation.get_status_desc()
    return context
