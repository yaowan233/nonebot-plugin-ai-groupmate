"""Value and audience declarations shared by task tools and the initial backfill."""

import re
import json
import hashlib
import unicodedata

from pydantic import Field, BaseModel


ROUND_REF = re.compile(r"⟦r:[0-9a-f]{32}⟧")
ESCROW = "@system:round-material"


class PrivateItem(BaseModel):
    recipient: str = Field(min_length=1, max_length=255, description="可接收此秘密的用户 ID")
    value: str = Field(min_length=1, max_length=200, description="需要保护的具体词、短语或单张牌")
    verify_at_end: bool | None = Field(
        default=None, description="主持人结算时需要用原值计算或核对就填 true。只作交付的口令填 false。"
    )
    reveal_at_end: bool = Field(default=False, description="仅当任务原规则要求结算时在原群公开，才设为 true")

    @property
    def verification_allowed(self) -> bool:
        # Preserve the settlement access of callers that only specify a release policy.
        return self.reveal_at_end if self.verify_at_end is None else self.verify_at_end


_RANK = r"(?:10|[2-9tjqka])"
_CARD = re.compile(rf"(?<![a-z0-9])({_RANK})([cdhs])(?![a-z0-9])", re.I)
_SUITS = {"♠": "s", "♣": "c", "♥": "h", "♦": "d", "黑桃": "s", "梅花": "c", "红桃": "h", "方片": "d", "方块": "d"}
_SUIT = "|".join(_SUITS)
_LABEL = re.compile(
    r"(底牌|手牌|卧底词|平民词|身份词|暗号|秘密代号|密令|口令|密码|验证码)(?:是|为)?\s*[：:]?\s*([^\n，。；！!;]+)"
)


def canonical(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("\ufe0f", "")
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    text = re.sub(rf"({_SUIT})\s*({_RANK})(?![a-z0-9])", lambda m: m[2] + _SUITS[m[1]], text)
    text = re.sub(rf"(?<![a-z0-9])({_RANK})\s*({_SUIT})", lambda m: m[1] + _SUITS[m[2]], text)
    return _CARD.sub(lambda m: ("t" if m[1] == "10" else m[1]) + m[2], text)


def card_pattern(value: str) -> str | None:
    card = _CARD.fullmatch(value)
    if not card:
        return None
    rank = "(?:10|t)" if card[1] == "t" else card[1]
    suit = "(?:" + "|".join(k for k, v in _SUITS.items() if v == card[2]) + ")"
    return rf"(?:(?<![a-z0-9]){rank}{card[2]}(?![a-z0-9])|(?<![a-z0-9]){rank}\s*{suit}\ufe0f?|{suit}\ufe0f?\s*{rank}(?![a-z0-9]))"


def matches(value: str, text: str) -> bool:
    # Preserve word boundaries for short Latin identifiers (e.g. As vs. task).
    if value.isascii() and value.isalnum():
        return re.search(r"(?<![a-z0-9])" + re.escape(value) + r"(?![a-z0-9])", text) is not None
    return value in text


def labeled_items(recipient: str, content: str):
    for label, raw in _LABEL.findall(content):
        if label in {"底牌", "手牌"}:
            for match in _CARD.finditer(canonical(raw)):
                yield PrivateItem(recipient=recipient, value=match[0], verify_at_end=True)
        else:
            value = raw.strip(" ：:“”「」【】《》'\"*")
            identifier = re.match(r"([A-Za-z0-9][A-Za-z0-9_-]*)(?=[(（，,。；;！!\s]|$)", value)
            if identifier:
                value = identifier[1]
            if 0 < len(value) <= 200:
                yield PrivateItem(recipient=recipient, value=value, verify_at_end=label in {"卧底词", "平民词", "身份词"})


def atomic_items(item: PrivateItem):
    # A grouped card declaration still applies to each independently disclosable card.
    raw = re.sub(r"^(?:你的)?(?:底牌|手牌)(?:是|为)?[：:\s]*", "", item.value.strip())
    normalized = canonical(raw)
    cards = list(_CARD.finditer(normalized))
    if (
        cards
        and (len(cards) > 1 or raw != item.value.strip())
        and not re.sub(r"[\s,，、;/|和与及]+", "", _CARD.sub("", normalized))
    ):
        for card in cards:
            yield item.model_copy(update={"value": card[0]})
    else:
        yield item


def declaration(bot_id, origin, private, name, item):
    value = canonical(item.value.strip())
    recipient = item.recipient.strip()
    if not value or not recipient:
        raise ValueError("Empty private item")
    identity = json.dumps([bot_id, origin, private, name, recipient, value])
    return {
        "id": hashlib.sha256(identity.encode()).hexdigest(),
        "bot_id": bot_id,
        "origin": origin,
        "private_origin": private,
        "task_name": name,
        "recipient": recipient,
        "value": value,
        "literal": item.value.strip(),
        "reveal_at_end": item.reveal_at_end,
    }
