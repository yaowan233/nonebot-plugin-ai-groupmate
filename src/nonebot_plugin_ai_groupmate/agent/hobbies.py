"""Recognise repeat interests locally. Only counts, never material, cross room boundaries."""

import re
import asyncio
import hashlib
import unicodedata
from typing import Any, Literal, Annotated
from datetime import datetime, timedelta
from collections import Counter
from dataclasses import dataclass
from collections.abc import Sequence

from nonebot import logger
from pydantic import Field, BaseModel, StringConstraints
from sqlalchemy import select, update
from sqlalchemy.orm import load_only
from nonebot_plugin_orm import get_session
from sqlalchemy.ext.asyncio import AsyncSession

from ..model import Initiative, InitiativePost
from .file_content import create_document
from .task_privacy import TaskAudience
from ..runtime_config import get_runtime_config

LIFETIME = timedelta(days=90)
WORK_SHARE_WINDOW = timedelta(days=7)
SEPARATION = timedelta(hours=1)
REVISIT_INTERVAL = timedelta(hours=6)
NEW_PROJECTS_PER_DAY = 3
WorkFormat = Literal["txt", "md", "json", "csv", "tsv"]
CONTENT_TYPES = {"txt": "text/plain", "md": "text/markdown", "json": "application/json",
                 "csv": "text/csv", "tsv": "text/tab-separated-values"}
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]


class Moment(BaseModel):
    """An optional impulse to share something that actually changed, independent of an invitation."""

    model_config = {"extra": "forbid", "str_strip_whitespace": True, "strict": True}
    change: str = Field(min_length=1, max_length=70, description="这次真实发生的小变化、卡住的地方或意外发现")
    reaction: str = Field(min_length=1, max_length=45, description="为什么此刻想说出来，哪怕没人回应")

    def describe(self) -> str:
        return f"{self.change}（{self.reaction}）"


class HobbyInput(BaseModel):
    theme: str = Field("", max_length=40, description="吸引我的一般问题或做法。可沿用，不要放群名、人名、原话")
    drive: str = Field(default="", max_length=100, description="一个作品结束后，没人看也还愿意反复尝试的部分。只记自己的偏好")
    basis: list[Title] = Field(default_factory=list, max_length=4, description="新立项时引用自己已有的本群便签标题")
    goal: str = Field("", max_length=120, description="想长期做成什么，新立项必填")
    work: str = Field("", max_length=3600, description="本轮实际写成的完整作品正文。修订时给完整新版，不写计划或文件路径")
    work_format: WorkFormat | None = Field(default=None, description="作品格式，默认沿用上一版或 txt")
    invite: str = Field("", max_length=120, description="愿意公开本版作品时，想请本群自愿参与的具体动作")
    excerpt: str = Field(default="", max_length=120, description="只愿意晒给本群的本版连续原文，不交出其余私稿")
    origins: list[int] = Field(default_factory=list, max_length=4, description="当初引起兴趣的本群片段编号，不能填消息 ID")
    rest: bool = Field(default=False, description="自己对整个方向失去兴趣才暂停。做完一版、想分享或无人回应都不需要设它")


def _compact(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _features(row: Initiative) -> set[str]:
    # Existing notes predate themes. Look for common fragments, not topic names.
    tokens = set()
    for term in re.findall(r"[^\W\d_]{3,}", unicodedata.normalize("NFKC", row.title + " " + row.thought).casefold()):
        tokens.update(term[i:i + 3] for i in range(len(term) - 2))
    return tokens


async def repeats(db: AsyncSession, bot_id: str, local: Sequence[Initiative], now: datetime) -> dict[tuple[str, str], int]:
    """Suggest candidates by local key. Never load a foreign project or its editions."""
    anchors = [r for r in local if r.kind in {"view", "wish"} and not r.project and r.expires_at > now]
    if not anchors:
        return {}
    pool = (await db.scalars(select(Initiative).options(load_only(
        Initiative.theme, Initiative.thought, Initiative.title, Initiative.updated_at,
    )).where(
        Initiative.bot_id == bot_id, Initiative.kind.in_(("view", "wish")), Initiative.expires_at > now,
    ).order_by(Initiative.updated_at.desc()).limit(160))).all()
    samples = [(r, _compact(r.theme or ""), _features(r)) for r in pool]
    # Boilerplate that appears throughout a large notebook is weak evidence.
    counts = Counter(token for _, _, tokens in samples for token in tokens)
    common = {token for token, n in counts.items() if n > max(3, len(pool) // 4)}
    hits = {}
    for own in anchors:
        theme, tokens = _compact(own.theme or ""), _features(own)
        matches = {r.updated_at.date() for r, label, terms in samples
                   if abs(r.updated_at - own.updated_at) >= SEPARATION and r.thought != own.thought
                   and ((len(theme) >= 2 and theme == label) or len((tokens & terms) - common) >= 3)}
        if matches or (own.first_attempt_at and own.updated_at - own.first_attempt_at >= SEPARATION):
            hits[own.session_id, own.title] = max(1, len(matches))
    return hits


async def settling_in(db: AsyncSession, bot: str, now: datetime) -> bool:
    """Account-wide pace for spontaneous starts, without importing another room's ideas."""
    starts = await db.scalars(select(Initiative.updated_at).where(
        Initiative.bot_id == bot, Initiative.kind == "wish", Initiative.expires_at > now,
        Initiative.project["since"].as_string() > (now - timedelta(days=1)).isoformat(timespec="seconds"),
    ).limit(NEW_PROJECTS_PER_DAY))
    return len(starts.all()) >= NEW_PROJECTS_PER_DAY


async def _revisit_project(db: AsyncSession, bot: str, now: datetime) -> bool:
    """Spend the account's next reflection on one older edition, never on sending it."""
    projects = (await db.scalars(select(Initiative).options(load_only(
        Initiative.project, Initiative.updated_at, Initiative.wake_reason, Initiative.wake_at, Initiative.revision,
        Initiative.feedback_at, Initiative.signals,
    )).where(
        Initiative.bot_id == bot, Initiative.kind == "wish", Initiative.project.is_not(None), Initiative.expires_at > now,
    ).order_by(Initiative.updated_at.desc()).limit(96))).all()
    if not projects:
        return False
    cutoff = now - REVISIT_INTERVAL
    if any((r.project or {}).get("reviewed_at", "") > cutoff.isoformat() for r in projects):
        return True
    p = InitiativePost
    feedback = {}
    for event in await db.execute(select(p.session_id, p.title, p.stopped, p.reaction, p.continued_by).where(
        p.bot_id == bot, p.title != "", p.created_at > now - timedelta(days=7), p.created_at <= now,
    ).order_by(p.created_at.desc())):
        feedback.setdefault((event.session_id, event.title), event)

    def rank(row: Initiative) -> tuple | None:
        project = row.project or {}
        if (row.wake_reason != "spent" or row.wake_at or row.feedback_at or row.signals or row.updated_at > cutoff
                or project.get("rest") or not project.get("editions") or project.get("plans_only", 0) >= 2):
            return None
        editions = project["editions"]
        version = editions[-1]["number"]
        days = project.get("days", len({e["at"][:10] for e in editions}))
        if project.get("reviewed") == version:
            # One extra, delayed look at a multi-day pursuit with its own motivation.
            if (not project.get("drive") or days < 2 or project.get("returned") == version
                    or project.get("reviewed_at", "") > (now - timedelta(days=7)).isoformat()):
                return None
        event = feedback.get((row.session_id, row.title))
        if event and event.stopped:
            return None
        # A response can inspire another attempt, but an audience is optional.
        joined = bool(event and event.continued_by and event.reaction not in {"answer", "unwelcome"})
        return (min(days, 7), bool(project.get("drive")), joined, min(version, 5), row.updated_at)

    eligible = [(priority, r) for r in projects if (priority := rank(r))]
    if not eligible:
        return False
    _, row = max(eligible, key=lambda pair: pair[0])
    project = dict(row.project or {})
    if project.get("reviewed") == project["editions"][-1]["number"]:
        project["returned"] = project["reviewed"]
    project.update(reviewed=project["editions"][-1]["number"], reviewed_at=now.isoformat())
    await db.execute(update(Initiative).where(
        Initiative.bot_id == bot, Initiative.session_id == row.session_id, Initiative.title == row.title,
        Initiative.revision == row.revision, Initiative.wake_reason == "spent", Initiative.wake_at.is_(None),
        Initiative.feedback_at.is_(None),
    ).values(wake_at=now, wake_reason="resume", project=project))
    return True


async def queue_reviews(now: datetime, bots: list[str]) -> None:
    """Prioritize returning to real work over starting more projects on every review."""
    config = get_runtime_config()
    if not (config.initiative_enabled and config.initiative_discovery_enabled and config.proactive_observation_enabled):
        return
    async with get_session() as db:
        for bot in bots:
            if await db.scalar(select(Initiative.title).where(
                Initiative.bot_id == bot, Initiative.wake_reason.in_(("reflect", "resume")), Initiative.expires_at > now,
                Initiative.wake_at > now - timedelta(hours=1),
            ).limit(1)):
                continue
            if await _revisit_project(db, bot, now) or await settling_in(db, bot, now):
                continue
            candidates = (await db.scalars(select(Initiative).where(
                Initiative.bot_id == bot, Initiative.kind == "view", Initiative.wake_reason.in_(("time", "explore_time")),
                Initiative.wake_at.is_(None), Initiative.expires_at > now,
            ).order_by(Initiative.updated_at.desc()).limit(160))).all()
            hits = await repeats(db, bot, candidates, now)
            if hits:
                row = max(candidates, key=lambda r: hits.get((r.session_id, r.title), 0))
            else:
                # Different topics can express the same preference. Let the model compare
                # its own local attempts, without labelling them a match in advance.
                row = next((r for r in candidates if any(
                    older.session_id == r.session_id and r.updated_at - older.updated_at >= SEPARATION
                    and r.thought != older.thought for older in candidates
                )), None)
            if not row:
                continue
            await db.execute(update(Initiative).where(
                Initiative.bot_id == bot, Initiative.session_id == row.session_id, Initiative.title == row.title,
                Initiative.revision == row.revision, Initiative.wake_reason == row.wake_reason,
            ).values(wake_at=now, wake_reason="reflect"))
        await db.commit()


def can_start(change: HobbyInput, rows: Sequence[Initiative], revisions: dict[str, str], hits: dict[str, int]) -> bool:
    basis = set(change.basis)
    if not basis or not change.goal:
        return False
    sources = [r for r in rows if r.title in basis and r.kind in {"wish", "view"} and not r.project
               and r.revision == revisions.get(r.title)]
    if len(sources) != len(basis):
        return False
    if basis.intersection(hits):
        return True
    times = [s.updated_at for s in sources]
    return max(times) - min(times) >= SEPARATION and len({s.thought for s in sources}) > 1


def revise(previous: dict | None, change: HobbyInput, now: datetime, *, planning: bool = False) -> dict | None:
    """Append a real edition, retaining the starting point and three recent versions."""
    at = now.isoformat(timespec="seconds")
    project: dict[str, Any] = dict(previous or {"since": at, "basis": change.basis, "editions": []})
    if change.goal:
        project["goal"] = change.goal
    if change.drive:
        project["drive"] = change.drive
    editions = project["editions"]
    if change.work:
        if "\x00" in change.work or not change.work.strip():
            return None
        fmt = change.work_format or (editions[-1]["format"] if editions else "txt")
        try:
            create_document(f"work.{fmt}", change.work)
        except (ValueError, RecursionError):
            return None
        digest = hashlib.sha256(" ".join(change.work.split()).encode()).hexdigest()
        if any(e["digest"] == digest for e in editions):
            return None
        version = editions[-1]["number"] + 1 if editions else 1
        days = project.get("days", len({e["at"][:10] for e in editions}))
        project["days"] = days + int(not editions or editions[-1]["at"][:10] != at[:10])
        editions = [*editions, {"number": version, "at": at, "digest": digest, "body": change.work, "format": fmt}]
        project["editions"] = editions[:1] + editions[1:][-3:]
        project["plans_only"] = 0
    elif previous and planning:
        project["plans_only"] = project.get("plans_only", 0) + 1
    project.pop("excerpt", None)
    if change.excerpt:
        if change.invite or not editions or not change.excerpt.strip() or change.excerpt not in editions[-1]["body"]:
            return None
        project["excerpt"] = change.excerpt
    if change.work or change.rest:
        project["rest"] = change.rest
    if change.invite:
        if not editions or project.get("offered") == editions[-1]["number"]:
            return None
        project["offered"] = editions[-1]["number"]
    return project


def preview(project: dict | None, invite: str | None) -> dict:
    if project and project.get("excerpt"):
        return {"只同意分享这一段": project["excerpt"]}
    if not project or not project["editions"] or not invite:
        return {}
    edition = project["editions"][-1]
    return {"已完成作品节选": edition["body"][:480], "想邀请大家": invite, "版本": edition["number"], "格式": edition["format"]}


def proposal(row: Initiative) -> dict:
    progress_only = (row.project or {}).get("progress_only")
    return {"题目": row.title, "自己的想法": row.thought, "想分享": row.share,
            "有这个想法的时间UTC": row.updated_at.isoformat(timespec="minutes"),
            **preview(row.project, None if progress_only else row.share)}


def working_copy(project: dict, *, focused: bool) -> dict:
    if not project["editions"]:
        return {}
    latest = project["editions"][-1]
    result: dict = {"已有作品": {
        "版本": latest["number"], "格式": latest["format"], "本版已提议": project.get("offered") == latest["number"],
        "正文" if focused else "节选": latest["body"] if focused else latest["body"][:220],
    }}
    if focused:
        result["旧版节选"] = [e["body"][:120] for e in project["editions"][:-1]]
    return result


def describe(row: Initiative, *, private: bool, focused: bool) -> dict:
    project = row.project
    if not project:
        return {}
    result: dict = {"长期目标": project["goal"], "开始于UTC": project["since"]}
    if private:
        result["起点"] = project["basis"]
        result["真正动手的天数"] = project.get("days", len({e["at"][:10] for e in project["editions"]}))
        if project.get("drive"):
            result["没人看也愿意做的事"] = project["drive"]
        if project.get("rest"):
            result["状态"] = "已经决定先搁置"
        if project.get("presented"):
            result["上次提过分享的版本"] = project["presented"]
        result.update(working_copy(project, focused=focused))
        if project.get("plans_only"):
            result["连续只改计划的次数"] = project["plans_only"]
    if receipt := project.get("receipt"):
        result["本群已发起的邀请"] = {"版本": receipt["number"], "发送于UTC": receipt["at"]}
        if not private:
            shared = next((e for e in project["editions"] if e["number"] == receipt["number"]), None)
            if shared:
                result["已分享作品节选"] = shared["body"][:240]
        if receipt.get("file_id"):
            result["群工作区文件ID（使用前检查是否仍在）"] = receipt["file_id"]
    return result


@dataclass(frozen=True)
class SharedEdition:
    """An account may offer one edition to one room. Later edits belong to that room."""
    title: str
    thought: str
    goal: str
    edition: dict


def _quotes_work(text: str, body: str) -> bool:
    """A reply can change direction after review. Require an excerpt of the proposed edition."""
    def compact(value: str) -> str:
        return "".join(unicodedata.normalize("NFKC", value).casefold().split())

    sample, sent = compact(body[:480]), compact(text)
    size = min(6, len(sample))
    return bool(size) and any(sample[i:i + size] in sent for i in range(len(sample) - size + 1))


async def invitation_sent(key: tuple[str, str], title: str, revision: str, platform: str,
                          message_id: str, text: str, now: datetime, shared: SharedEdition | None = None) -> None:
    """Publish only a reviewed, spent invitation with a confirmed text receipt."""
    from . import plugin_data_dir
    from .file_workspace import FileWorkspace

    config = get_runtime_config()
    if not (config.initiative_enabled and config.initiative_discovery_enabled and config.proactive_observation_enabled):
        return
    if shared and await TaskAudience(*key, False).check(
            "\n".join([shared.title, shared.thought, shared.goal, shared.edition["body"]]), key[1], False):
        return
    async with get_session() as db:
        where = (Initiative.bot_id == key[0], Initiative.session_id == key[1])
        if shared:
            existing = (await db.scalars(select(Initiative).where(*where).with_for_update())).all()
            if any(r.title == title for r in existing) or sum(r.kind == "wish" and r.expires_at > now for r in existing) >= 3:
                return
            row = Initiative(bot_id=key[0], session_id=key[1], title=title, revision=revision, kind="wish",
                             sources=[], signals=[], thought=shared.thought, wake_reason="spent",
                             updated_at=now, expires_at=now + LIFETIME,
                             project={"since": now.isoformat(), "basis": [], "goal": shared.goal,
                                      "editions": [shared.edition], "offered": shared.edition["number"]})
            db.add(row)
        else:
            row = await db.scalar(select(Initiative).where(
                *where, Initiative.title == title, Initiative.revision == revision, Initiative.share.is_(None),
                Initiative.project.is_not(None), Initiative.expires_at > now,
            ).with_for_update())
        if not row or not row.project or not row.project["editions"]:
            return
        project = row.project
        edition = project["editions"][-1]
        number = edition["number"]
        if (project.get("progress_only") or project.get("offered") != number or project.get("receipt", {}).get("number") == number
                or not _quotes_work(text, edition["body"])):
            return
        receipt = {"at": now.isoformat(), "platform": platform, "message_id": message_id, "number": number}
        if config.agent_file_tools_enabled and not await TaskAudience(*key, False).check(
            title + "\n" + edition["body"], key[1], False,
        ):
            # The owner is the bot, never the last person to speak in this room.
            try:
                workspace = FileWorkspace(plugin_data_dir / "agent_files", session_id=key[1], user_id=key[0],
                                          bot_id=key[0], is_private=False)
                fmt = edition["format"]
                name = f"{title} v{number}.{fmt}"
                artifact = await asyncio.to_thread(workspace.save, create_document(name, edition["body"]), name,
                                                   content_type=CONTENT_TYPES[fmt], source_key=f"hobby:{key[0]}:{revision}")
                receipt["file_id"] = artifact.file_id
            except (ValueError, OSError) as error:
                logger.warning(f"[长期爱好] 群工作区未导出 type={type(error).__name__}")
        row.project = {**project, "receipt": receipt}
        if not row.wake_reason.endswith("watch"):
            # An independent look after the feedback window must not consume the next private step.
            from .feedback import FEEDBACK_WINDOW

            row.feedback_at = now + FEEDBACK_WINDOW + timedelta(minutes=2)
        await db.commit()
