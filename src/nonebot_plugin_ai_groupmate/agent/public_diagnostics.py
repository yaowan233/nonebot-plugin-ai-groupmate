"""Bounded, local diagnostics for account-only public discovery.

Build records from selected fields. Never serialize prompts, replies, configuration,
headers, exception messages, prior notes or search results.
"""

import re
import json
import uuid
import hashlib
import sqlite3
import unicodedata
from typing import Any
from pathlib import Path
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import field, dataclass
from collections.abc import Iterator

from nonebot import logger

_attempts: ContextVar[list[dict] | None] = ContextVar("public_discovery_attempts", default=None)
_PRIVATE = re.compile(
    r"密码|口令|令牌|密[钥鑰]|秘钥|账号|帐号|群号|手机|电话|邮箱|住址|微信|身份证|验证码|凭据|私钥|"
    r"password|passphrase|secret|cookie|bearer|auth|token|credential|api[ -]?key|sk-|https?|www|qq|"
    r"[a-z0-9]{20,}|(?:\d[ -]*){5}", re.I,
)


def contains_private_details(value: str) -> bool:
    return bool(_PRIVATE.search(unicodedata.normalize("NFKC", value)))


def safe_topic(query: str) -> str:
    """Only retain a short public question, hiding the whole value on any suspicion."""
    text = unicodedata.normalize("NFKC", query)
    if not text:
        return ""
    if (not re.fullmatch(r"[\u3400-\u9fff\u3040-\u30ffA-Za-z0-9 ,?!、。()《》「」-]{1,48}", text)
            or contains_private_details(text)):
        return "[已隐藏]"
    return text


def request_id(value: object) -> str:
    if isinstance(value, str) and re.fullmatch(r"(?:req_[A-Za-z0-9_-]{4,96}|[0-9a-fA-F]{32}|"
                                               r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})", value):
        return value
    return ""


def begin_attempt() -> dict | None:
    attempts = _attempts.get()
    if attempts is None:
        return None
    item: dict = {"client_id": uuid.uuid4().hex}
    attempts.append(item)
    return item


def _label(value: object) -> str:
    if isinstance(value, str) and re.fullmatch(r"[\w.-]{1,80}", value) and not value.lower().startswith(("sk-", "sk_")):
        return value
    return ""


@dataclass
class Trace:
    calls: list[dict] = field(default_factory=list)
    error_type: str = ""

    @contextmanager
    def model_call(self, stage: str, schema: dict) -> Iterator[dict]:
        digest = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
        call: dict = {"stage": stage, "schema_sha256": digest, "attempts": []}
        self.calls.append(call)
        token = _attempts.set(call["attempts"])
        try:
            yield call
        finally:
            _attempts.reset(token)

    def save(self, path: Path, run_id: str, stamp: float, stage: str, status: str, *, query: str,
             model: Any, config: Any, mode: str, resumed: bool, reading: bool, prior: bool, sources: int) -> None:
        # A busy or damaged diagnostics table must not undo the journal or its cooldown.
        try:
            detail = {
                "topic": safe_topic(query), "mode": mode, "resumed": resumed, "reading": reading,
                "has_prior": prior, "source_count": sources, "error_type": _label(self.error_type),
                "api_format": _label(config.chat_api_format),
                "model": _label(getattr(model, "model", None)) or _label(config.chat_model or config.base_model),
                "effort": _label(getattr(model, "effort", None) or config.chat_reasoning_effort),
                "calls": self.calls,
            }
            with closing(sqlite3.connect(path, timeout=0.5)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS public_diagnostics (run_id TEXT PRIMARY KEY, "
                           "created_at REAL, stage TEXT, status TEXT, detail TEXT)")
                db.execute("INSERT INTO public_diagnostics VALUES (?,?,?,?,?)",
                           (run_id, stamp, stage, status, json.dumps(detail, ensure_ascii=False)))
                db.execute("DELETE FROM public_diagnostics WHERE created_at <= ? OR rowid IN "
                           "(SELECT rowid FROM public_diagnostics ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET 128)",
                           (stamp - 7 * 86400,))
        except Exception as exc:
            logger.warning(f"[公开探索] 诊断写入失败 run={run_id} error_type={type(exc).__name__}")
