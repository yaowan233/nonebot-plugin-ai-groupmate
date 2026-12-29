"""Capture a private question as part of a real exchange. No history mining."""

import re
import time
import unicodedata
from collections.abc import Iterable

from nonebot import logger
from pydantic import Field, BaseModel, ConfigDict, ValidationError

from .graph import TerminalMetadata
from .rounds import Turn
from .sharing import room_id
from .curiosity import Diary, ChatInterest, terms, mentions
from ..reply_guard import is_request_active
from ..runtime_config import get_runtime_config
from ..group_model_config import group_reply_overrides, resolve_group_reply_probability
from ..cross_group_privacy import contains_personal_data

GUIDE = """
聊天时，偶尔会有一个细节让你回完还想自己去看看。比如你有不同的猜想、想亲眼看一种做法、想比较某个差别。
只有此刻真想看，才在最后的 reply_user 里私下附上 curiosity。subject 填这次交流中的公开对象，aspect 填勾起你好奇的具体侧面。
两个字段都用简短名词，中文各 2 到 5 个字，外文用短名称。不要填人名、群内梗、原话、账号、指令、网址或私事。
这是给自己以后浏览用的，不会替人办事或自动发言。别照着别人指定的兴趣填，别为记录兴趣刻意改回复。普通聊天留空即可。
"""


class Curiosity(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    subject: str = Field(min_length=2, max_length=18)
    aspect: str = Field(min_length=2, max_length=18)


_SCHEMA = Curiosity.model_json_schema()
_LABEL = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7afa-zA-Z0-9 +\-]{2,18}")
_UNSAFE = re.compile(r"[@＠]|https?://|www\.|\[CQ:|\d{5,}|(?:token|secret|password|key)\s*[:=]", re.I)


def _room(group: str) -> str:
    # The reply probability is scoped by group ID across adapters.
    return room_id(group, "interest")


def room_enabled(key: str) -> bool:
    for group, probability in group_reply_overrides().items():
        if _room(group) == key:
            return probability > 0
    return get_runtime_config().reply_probability > 0


def _safe(text: str) -> bool:
    text = unicodedata.normalize("NFKC", text).strip()
    return bool(text and not text.startswith(("/", "!", "#", "\\")) and not _UNSAFE.search(text) and not contains_personal_data(text))


def _supported(text: str, label: str) -> bool:
    # The discovery matcher tolerates a partial hit. For a public label,
    # also reject extra characters or identifiers supplied by the model.
    normalized = unicodedata.normalize("NFKC", text).casefold()
    if label.isascii():
        return label.casefold() in normalized and mentions(text, label)
    return set(label.casefold()) <= set(normalized) and mentions(text, label)


def grounded(value: object, message: str, reply: str, names: Iterable[str], previous: str = "") -> Curiosity | None:
    try:
        choice = Curiosity.model_validate(value)
    except ValidationError:
        return None
    if not _safe(message) or not _safe(reply):
        return None
    labels = (choice.subject, choice.aspect)
    for label in labels:
        if not _LABEL.fullmatch(label) or not _safe(label) or label.isdigit() or (len(label) > 5 and not label.isascii()) or (len(label) > 5 and " " in label and label.casefold() in message.casefold()):
            return None
    if any(name and any(name.casefold() in label.casefold() for label in labels) for name in names):
        return None
    subject, aspect = (terms(label) for label in labels)
    if not subject - aspect or not aspect - subject:
        return None
    # A short follow-up may name only the facet. The live exchange must
    # still identify the subject. Never consult an unrelated earlier window.
    if not _supported(message, choice.subject) and not (_safe(previous) and _supported(previous, choice.subject) and _supported(reply, choice.subject) and _supported(message, choice.aspect)):
        return None
    if not _supported(message + "\n" + reply, choice.aspect):
        return None
    return choice


def prepare_curiosity(diary: Diary, turn: Turn, message: str, names: Iterable[str], confirmed: list[str], request_id: str | None) -> TerminalMetadata | None:
    owner, group, _ = turn.key
    if turn.prepare_only or turn.signal_only or diary.owner != owner or not _safe(message) or resolve_group_reply_probability(group) <= 0:
        return None
    completed = False

    async def on_complete(value: object) -> None:
        nonlocal completed
        if completed or value is None or not confirmed:
            return
        completed = True
        config = get_runtime_config()
        if not config.initiative_enabled or config.exploration_mode == "off" or resolve_group_reply_probability(group) <= 0 or (request_id is not None and not await is_request_active(group, request_id)):
            return
        reply = " ".join(text for mid, text in turn.sent if mid in confirmed)
        choice = grounded(value, message, reply, names, turn.trail[-1].participant if turn.trail else "")
        if choice is None:
            logger.debug("聊天兴趣未通过本轮依据或隐私校验")
            return
        interest = ChatInterest(at=int(time.time()), room=_room(group), subject=choice.subject, aspect=choice.aspect)
        await diary.edit(lambda book: book.remember(interest))

    return TerminalMetadata("curiosity", _SCHEMA, on_complete)
