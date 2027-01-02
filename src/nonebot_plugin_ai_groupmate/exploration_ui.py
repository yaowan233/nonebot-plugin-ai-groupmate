"""Private activity view for authenticated administrators. No remote resources."""
import time
from html import escape
from datetime import datetime

from .config import ScopedConfig
from .agent.curiosity import Journal
from .agent.subscriptions import NAMES

ACTIONS = {
    "search": "搜索", "image_search": "搜图", "read": "阅读", "save": "收藏", "follow": "关注", "unfollow": "取消关注",
    "revisit": "重读", "private": "收回分享意愿", "read_failed": "网页读取失败",
    "reschedule": "调整间隔（分钟）", "deferred": "留到下次", "inspect": "查看媒体", "media_failed": "媒体不可用",
    "original": "查看原文", "original_failed": "原文不可用",
    "rest": "暂停", "poll": "订阅更新数", "paused": "暂缓", "feed_failed": "订阅失败", "rejected": "未执行",
    "checking": "评估时机", "open": "交给主模型", "wait": "等一等", "pass": "放下", "preview": "适合开场，仅预演",
    "failed": "评估失败", "attempted": "尝试发送，未确认", "delivered": "已送达", "silent": "主模型未发言",
}
MODES = {"off": "关闭", "preview": "只浏览和预演", "share": "允许自主分享"}
TASTES = {"like": "喜欢", "mixed": "有好有坏", "dislike": "不喜欢", "curious": "好奇"}
REACTIONS = {"bad_time": "时机不合适", "already_known": "已经知道", "correction": "有人纠正",
             "uninterested": "不想继续", "engaged": "感兴趣"}


def _time(at: int) -> str:
    return datetime.fromtimestamp(at).strftime("%m-%d %H:%M") if at else "未安排"


def _account(owner: str, book: Journal, config: ScopedConfig, now: int) -> str:
    sessions = book.sessions if book.day == now // 86400 else 0
    slot = book.next_slot(config.exploration_daily_sessions)
    media = book.media_attempts if book.day == now // 86400 else 0
    sites = " · ".join(f"{escape(host)} {len(v)} 次" for host, v in book.recent_sites(now).items())
    tastes = " · ".join(f"{escape(name)} {days} 天" for name, days in book.tastes(now).items() if days >= 2)
    interests = "".join(
        f"<li><small>{_time(i.at)} · {'想接着看' if i.follow_up else '等下次再试' if i.attempts else '待看'}</small><b>{escape(i.subject)}</b>　{escape(i.aspect)}" + (f"<small>{escape(i.follow_up)}</small>" if i.follow_up else "") + "</li>"
        for i in sorted(book.interests, key=lambda item: -item.at)
        if i.active(now)
    )
    sources = "".join(
        f"<li><b>{escape(NAMES[s.kind])}</b>　{escape(s.label)}"
        f"<small>间隔 {s.minutes} 分钟 · 最早 {_time(max(s.due, slot))} 查看"
        + (f" · 连续失败 {s.failures} 次 · {escape(s.error)}" if s.failures else "")
        + (" · 等待首次读取" if s.needs_baseline else "") + "</small></li>"
        for s in sorted(book.sources, key=lambda source: source.due))
    notes = "".join(
        f'<li><small>{_time(n.at)} · {escape(n.interest)} · {escape(n.basis)} · {"想分享" if n.share else "只给自己"}</small>'
        f'<b>{escape(n.title)}</b><q>{escape(n.detail)}</q>{TASTES[n.taste]} · {escape(n.reaction)}'
        + (f"<small>想聊　{escape(n.angle)}</small>" if n.share and n.angle else "")
        + (f"<small>还想试　{escape(n.next_idea)}</small>" if n.next_idea else "")
        + f"<small>{escape(n.url)}</small></li>"
        for n in reversed(book.notes))
    events = [(v.at, v.action, ("从群聊兴趣出发 · " if v.guided else "") + v.label,
               " · ".join(filter(None, (v.look_for, v.url)))) for v in book.history]
    events.extend((r.at, r.action, f"{r.topic} · 群 {r.room[:6]}" + (f" · {REACTIONS[r.feedback]}" if r.feedback in REACTIONS else ""),
                   f"最早复看 {_time(r.after)}" if r.action in {"wait", "failed"} else "") for r in book.reviews)
    timeline = "".join(
        f"<li><small>{_time(at)} · {escape(ACTIONS.get(action, action))}</small>{escape(label)}"
        f"<small>{escape(url)}</small></li>"
        for at, action, label, url in sorted(events, key=lambda e: e[0])[::-1])
    return f"""<section><h2>{escape(owner)}</h2>
    <p>浏览轮数 {sessions} / {config.exploration_daily_sessions}　·　查看媒体 {media} / {config.exploration_daily_media}　·　下次计划 {_time(max(book.wake, slot))}</p>
    <p>近 24 小时阅读尝试　{sites or '暂无'}</p>
    <p>下次想做　{escape(book.next_idea) or '还没定'}</p>
    <p>多天关注　{tastes or '仍在积累'}</p>
    <details open><summary>聊天时想看的东西</summary><ul>{interests or '还没有待看的话题'}</ul></details>
    <details open><summary>正在关注　{len(book.sources)} / {config.exploration_max_sources}　·　待看 {len(book.inbox)} 条</summary><ul>{sources}</ul></details>
    <div><article><h3>最近活动</h3><ul>{timeline or '还没有活动'}</ul></article>
    <article><h3>阅读与感想</h3><ul>{notes or '还没有收藏'}</ul></article></div></section>"""


def render_exploration(reports: list[tuple[str, Journal]], config: ScopedConfig, settings_path: str) -> str:
    now = int(time.time())
    status = MODES[config.exploration_mode] if config.initiative_enabled else "自主能力已关闭"
    body = "".join(_account(owner, book, config, now) for owner, book in reports)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>浏览手记</title>
<style>
body{{font:16px/1.6 system-ui,sans-serif;color:#1a3035;background:#f2f6f5;margin:32px auto;max-width:1050px;padding:0 18px}}
section{{padding:22px;margin:22px 0;background:white;border-radius:16px;border:1px solid #d9e4e1}}
a,summary{{color:#146759;cursor:pointer}}h1,h2,h3{{margin:.3em 0}}small,q{{display:block;color:#526768}}
div{{display:grid;grid-template-columns:1fr 1fr;gap:32px;margin-top:18px}}article{{min-width:0}}
ul{{list-style:none;padding:0;margin:0}}li{{border-top:1px solid #d9e4e1;padding:12px 0}}body{{overflow-wrap:anywhere}}
@media(max-width:660px){{div{{display:block}}article{{margin-top:18px}}}}
</style><a href="{escape(settings_path)}">← 配置中心</a><h1>浏览手记</h1>
<p>{status}　·　仅管理员可见。时间按服务器当地时间显示，预算按 UTC 日重置。</p>
{body or '<section>还没有记录。在基础行为中开启自主浏览后，可以在这里查看活动。</section>'}</html>"""
