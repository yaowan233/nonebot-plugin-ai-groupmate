"""Inputs for choosing what to explore. No posting or account actions."""

import json
import hashlib
import sqlite3
import unicodedata
from pathlib import Path
from datetime import datetime
from contextlib import closing

from .public_diagnostics import contains_private_details

HALF_DAY = 12 * 3600
DAY = 2 * HALF_DAY


def reserve_browse(path: Path, stamp: float) -> str:
    """A single public digest for the installation. Reserve before network I/O."""
    with closing(sqlite3.connect(path, timeout=2)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS browse (kind TEXT PRIMARY KEY, at REAL, pages TEXT)")
        last = db.execute("SELECT kind,at FROM browse ORDER BY at DESC LIMIT 1").fetchone()
        if last and stamp - last[1] < HALF_DAY:
            return ""
        prepare(db, stamp)
        kind = "general" if last and last[0] == "news" else "news"
        db.execute("INSERT OR REPLACE INTO browse VALUES (?, ?, '[]')", (kind, stamp))
        return kind


def save_pages(path: Path, stamp: float, kind: str, pages: list[dict]) -> None:
    seen = set()
    distinct = []
    for page in pages:
        key = _title(page)
        if key and key not in seen:
            seen.add(key)
            distinct.append(page)
    with closing(sqlite3.connect(path, timeout=2)) as db, db:
        db.execute("UPDATE browse SET pages=? WHERE kind=? AND at=?", (json.dumps(distinct, ensure_ascii=False), kind, stamp))


def _title(item: dict) -> str:
    value = item.get("title") or item.get("excerpt", "")[:80]
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def _fresh_pages(db: sqlite3.Connection, bot_id: str, stamp: float, notes: list[dict]) -> list[dict]:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='browse'").fetchone():
        return []
    history = [s for n in notes for s in (n, *n.get("previous", []))]
    seen = {s.get("url") for s in history}
    titles = {_title(s) for s in history}
    pages = []
    for kind, at, raw in db.execute("SELECT kind,at,pages FROM browse WHERE at>? AND at<=? ORDER BY at DESC",
                                    (stamp - DAY, stamp)):
        # Vary the order between accounts and visits without assigning them a favourite subject.
        def rank(page: dict) -> bytes:
            return hashlib.sha256(f"{bot_id}/{int(stamp // 21600)}/{page['url']}".encode()).digest()

        for item in sorted(json.loads(raw), key=rank):
            if item["url"] not in seen and _title(item) not in titles:
                seen.add(item["url"])
                titles.add(_title(item))
                pages.append(dict(item, kind=kind, at=at))
    return pages


def _label(note: dict) -> str:
    return note.get("theme") or note.get("_pursuit") or note["query"]


def prepare(db: sqlite3.Connection, stamp: float) -> None:
    db.execute("CREATE TABLE IF NOT EXISTS preferences (account TEXT, label TEXT, drive TEXT, days INTEGER, "
               "last_day TEXT, at REAL, PRIMARY KEY(account,label))")
    db.execute("DELETE FROM preferences WHERE at<=? OR (days=1 AND at<=?)", (stamp - 180 * DAY, stamp - 14 * DAY))


def remember(db: sqlite3.Connection, bot_id: str, status: str, note: dict | None, prior: dict | None) -> None:
    """Update only on a committed choice. Return visits, never popularity, establish a preference."""
    if status == "dropped" and prior:
        db.execute("DELETE FROM preferences WHERE account=? AND label=?", (bot_id, _label(prior)))
    if status != "saved" or not note:
        return
    label = _label(note)
    if contains_private_details(label):
        return
    if prior and _label(prior) != label:
        # An experiment might only acquire a name on a later visit.
        db.execute("UPDATE OR IGNORE preferences SET label=? WHERE account=? AND label=?", (label, bot_id, _label(prior)))
        db.execute("DELETE FROM preferences WHERE account=? AND label=?", (bot_id, _label(prior)))
    drive = note.get("drive", "")
    db.execute(
        "INSERT INTO preferences VALUES (?,?,?,1,?,?) ON CONFLICT(account,label) DO UPDATE SET "
        "days=days+(preferences.last_day<>excluded.last_day), last_day=excluded.last_day, "
        "at=excluded.at, drive=CASE WHEN excluded.drive='' THEN preferences.drive ELSE excluded.drive END",
        (bot_id, label, "" if contains_private_details(drive) else drive,
         datetime.fromtimestamp(note["at"]).date().isoformat(), note["at"]),
    )
    # Keep room for new experiments even when old favourites occupy all protected slots.
    db.execute("DELETE FROM preferences WHERE account=? AND rowid NOT IN "
               "(SELECT rowid FROM preferences WHERE account=? ORDER BY at DESC LIMIT 6) AND rowid NOT IN "
               "(SELECT rowid FROM preferences WHERE account=? AND days>=2 ORDER BY at DESC LIMIT 6)",
               (bot_id, bot_id, bot_id))


def load(path: Path, bot_id: str, stamp: float, notes: list[dict]) -> tuple[list[dict], list[dict]]:
    with closing(sqlite3.connect(path, timeout=2)) as db:
        paused = {_label(n) for n in notes if n.get("paused")}
        rows = db.execute("SELECT label,drive,days FROM preferences WHERE account=? AND days>=2 ORDER BY "
                          "days/(1+max(0,?-at)/?) DESC,at DESC", (bot_id, stamp, float(30 * DAY)))
        likes = [{"方向": label, "乐趣": drive, "投入天数": days} for label, drive, days in rows if label not in paused]
        return _fresh_pages(db, bot_id, stamp, notes), likes[:5]


def previews(pages: list[dict]) -> list[dict]:
    return [{"编号": i, "来源": "近期新闻" if p["kind"] == "news" else "一周见闻",
             "看到时间": datetime.fromtimestamp(p["at"]).isoformat(timespec="minutes"),
             "标题": p["title"], "线索": p["excerpt"][:100]} for i, p in enumerate(pages, 1)]
