"""Recover a missed QQ message from this turn's verified OneBot reply only."""

import asyncio

from nonebot.adapters import Bot, Event

from . import web_fetch
from .file_workspace import FileTaskError
from ..message_metadata import is_reliable_platform_id
from ..structured_message import adapter_name


async def _read_image(url: str) -> bytes | None:
    try:
        host = web_fetch.public_url(url).host
        if not any(host == domain or host.endswith("." + domain) for domain in ("qq.com", "qq.com.cn", "qpic.cn")):
            return None
        return (await asyncio.wait_for(web_fetch.download_public_url(url), timeout=6)).data
    except (FileTaskError, OSError, asyncio.TimeoutError):
        return None


async def embedded_quote(
    bot: Bot | None, event: Event | None, session_id: str, is_private: bool, reply_to_id: str,
) -> tuple[tuple[str, str] | None, list[bytes], bool] | None:
    """Never fetch by a bare message ID or put signed URLs into history or prompts."""
    if not bot or adapter_name(bot) != "OneBot V11" or not is_reliable_platform_id(reply_to_id):
        return None
    from nonebot.adapters.onebot.v11 import GroupMessageEvent, PrivateMessageEvent

    if not isinstance(event, (GroupMessageEvent, PrivateMessageEvent)) or str(event.self_id) != str(bot.self_id):
        return None
    reply = event.reply
    if not reply or str(reply.message_id) != reply_to_id or reply.message_type != event.message_type:
        return None
    if str(getattr(reply, "self_id", event.self_id)) != str(bot.self_id):
        return None
    if is_private:
        if not isinstance(event, PrivateMessageEvent) or str(event.user_id) != session_id:
            return None
        if str(reply.sender.user_id) not in {session_id, str(bot.self_id)}:
            return None
    elif (not isinstance(event, GroupMessageEvent) or str(event.group_id) != session_id
          or str(getattr(reply, "group_id", "")) != session_id):
        return None

    text = "".join(str(s.data.get("text") or "") for s in reply.message if s.type == "text").strip()
    name = reply.sender.card or reply.sender.nickname or str(reply.sender.user_id or "群友")
    urls = [str(s.data.get("url") or "") for s in reply.message if s.type == "image"]
    images = await asyncio.gather(*(_read_image(url) for url in urls[:3]))
    available = [data for data in images if data]
    return ((name, text[:4000]) if text else None, available, len(available) < len(urls))
