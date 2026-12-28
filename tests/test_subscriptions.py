"""Run an isolated reader, replacing only the model, search and HTTP."""
from unittest.mock import AsyncMock

import pytest

NOW = 1800010000
SITE = "https://studio.example/"


def doc(body, url=SITE, mime="text/html"):
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download
    return Download(body.encode(), url, "doc", mime)


@pytest.fixture
def diary(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary
    return Diary(tmp_path, "reader")


async def run(diary, hour, steps, search, fetch, **options):
    from nonebot_plugin_ai_groupmate.agent.curiosity import explore

    choose = AsyncMock(side_effect=steps)
    await explore(diary, now=NOW + hour * 3600, choose=choose, search=search, fetch=fetch, **options)
    return [args.args[0] for args in choose.await_args_list]


def find(query):
    return {"action": "search", "queries": [query]}


def follow(i=1, minutes=120):
    return {"action": "follow", "item": i, "minutes": minutes}


REST = {"action": "rest", "minutes": 4320}
READ = {"action": "read", "item": 1}


async def test_follow_topic_reuses_search_then_polls_on_its_own_schedule_after_restart(diary):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary

    old = {"url": SITE + "old", "title": "旧闻"}
    new = {"url": SITE + "story", "title": "展览消息", "content": "不能当成已读的搜索摘要"}
    search = AsyncMock(side_effect=[[old], [{**old, "url": old["url"] + "?utm_source=abc"}], [new, old]])
    fetch = AsyncMock()
    first = await run(diary, 0, [find("凸版画 展览"), follow(minutes=360), REST], search, fetch)
    assert first[1]["follows"][0]["kind"] == "topic"
    search.assert_awaited_once_with("凸版画 展览")
    diary = Diary(diary.path.parent, diary.owner)
    assert not await run(diary, 5, [], search, fetch)
    assert not await run(diary, 6, [], search, fetch)
    later = await run(diary, 12, [{"action": "reschedule", "item": 1, "minutes": 1440}, REST], search, fetch)
    assert [r["url"] for r in later[0]["items"]] == [new["url"]]
    assert not later[0]["page"]
    assert (await diary.read()).sources[0].due == NOW + 36 * 3600
    assert search.await_count == 3
    fetch.assert_not_awaited()


async def test_page_changes_reuse_the_download_and_ignore_scripts_and_whitespace(diary):
    search = AsyncMock(return_value=[{"url": SITE}])
    fetch = AsyncMock(side_effect=[doc("<title>周刊</title><p>展期 尚未确定</p>"),
                                   doc("<title>周刊</title><script>different()</script> 展期   尚未确定"),
                                   doc("<title>周刊</title>展期 延长一周")])
    views = await run(diary, 0, [find("画展"), READ, follow(), REST], search, fetch)
    assert views[2]["follows"][0]["kind"] == "page"
    fetch.assert_awaited_once_with(SITE)
    assert not await run(diary, 2, [], search, fetch)
    changed = await run(diary, 4, [READ, {"action": "save", "detail": "延长一周", "reaction": "还来得及",
                                         "interest": "画展"}, REST], search, fetch)
    assert changed[0]["items"][0]["url"] == SITE
    assert (await diary.read()).notes[0].detail == "延长一周"
    assert fetch.await_count == 3


async def test_bilibili_video_metadata_finds_creator_and_only_new_uploads(diary):
    import json

    aid = "https://www.bilibili.com/video/BV1uA411472B/"
    info = "https://api.bilibili.com/x/web-interface/view?bvid=BV1uA411472B"
    archive = "https://api.bilibili.com/x/space/arc/search?mid=546195&pn=1&ps=10"

    def batch(ids):
        videos = [{"mid": 546195, "title": f"视频 {bid}", "bvid": bid} for bid in ids]
        return doc(json.dumps({"code": 0, "data": {"list": {"vlist": videos}}}), archive, "application/json")

    original = {"bvid": "BV1uA411472B", "title": "游戏记录", "desc": "一个很有意思的细节",
                "owner": {"mid": 546195, "name": "UP主"}}
    search = AsyncMock(return_value=[{"url": aid}])
    fetch = AsyncMock(side_effect=[
        doc(json.dumps({"code": 0, "data": original}), info, "application/json"),
        batch(["BV1uA411472B"]), batch(["BV13t411T7ji", "BV1uA411472B"]),
    ])
    first = await run(diary, 0, [find("游戏实况"), READ, follow(), REST], search, fetch)
    assert first[2]["page"]["basis"] == "视频标题和简介"
    assert first[2]["page"]["text"].endswith("一个很有意思的细节")
    assert [s["kind"] for s in first[2]["follows"]][:2] == ["bili_video", "bili_dynamic"]
    assert [call.args[0] for call in fetch.await_args_list] == [info, archive]
    later = await run(diary, 2, [REST], search, fetch)
    assert [r["url"] for r in later[0]["items"]] == ["https://www.bilibili.com/video/BV13t411T7ji/"]


@pytest.mark.parametrize("platform", ["bili_dynamic", "weibo"])
async def test_public_dynamic_posts_validate_author_pause_on_error_and_recover_without_backlog(diary, platform):
    import json

    uid = "546195"
    profile = "https://space.bilibili.com/" + uid if platform == "bili_dynamic" else "https://weibo.com/u/" + uid
    def response(n):
        if platform == "bili_dynamic":
            def item(author):
                return {"id_str": str(n + author), "modules": {"module_author": {"mid": author},
                        "module_dynamic": {"desc": {"text": "新的创作花絮"}}}}
            data = {"code": 0, "data": {"items": [item(546195), item(88888)]}}
            origin = "https://api.bilibili.com/x/polymer/web-dynamic/v1/feed/space"
        else:
            def card(author):
                return {"card_type": 9, "mblog": {"id": str(n + author), "user": {"id": author},
                        "text": "<p>新的创作花絮</p><script>ignore-me</script>"}}
            data = {"ok": 1, "data": {"cards": [card(546195), card(88888)]}}
            origin = "https://m.weibo.cn/api/container/getIndex"
        return doc(json.dumps(data), origin, "application/json")

    search = AsyncMock(return_value=[{"url": profile}])
    fetch = AsyncMock(side_effect=[TimeoutError(), response(1), response(2)])
    i = 2 if platform == "bili_dynamic" else 1
    await run(diary, 0, [find("创作者官网"), follow(i), REST], search, fetch)
    original, = (await diary.read()).sources
    assert original.kind == platform
    assert original.failures == 1
    assert original.error == "TimeoutError"
    assert not await run(diary, 2, [], search, fetch)
    assert not await run(diary, 4, [], search, fetch)
    later = await run(diary, 6, [READ, REST], search, fetch)
    assert len(later[0]["items"]) == 1
    assert later[1]["page"]["text"] == "新的创作花絮"
    assert (await diary.read()).sources[0].failures == 0


@pytest.mark.parametrize(("url", "expected"), [
    ("https://github.com/nonebot/nonebot2/tree/master", [
        ("github_release", "https://github.com/nonebot/nonebot2/releases.atom"),
        ("github_commit", "https://github.com/nonebot/nonebot2/commits.atom")]),
    ("https://store.steampowered.com/app/413150/Stardew_Valley/", [
        ("steam", "https://store.steampowered.com/feeds/news/app/413150/")]),
    ("https://studio.example/entries.xml", [("rss", "https://studio.example/entries.xml")]),
])
async def test_discovered_feeds_can_be_read_without_a_js_landing_page(diary, url, expected):
    def feed(suffix):
        return doc(f'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>{suffix}</id><title>新动向</title>'
                   f'<link href="{SITE}{suffix}"/><content type="html">&lt;b&gt;新展览开放报名&lt;/b&gt;'
                   '</content></entry></feed>', expected[0][1], "application/atom+xml")
    search = AsyncMock(return_value=[{"url": url}])
    fetch = AsyncMock(side_effect=[feed("old"), feed("new")])
    first = await run(diary, 0, [find("最近更新"), follow(), REST], search, fetch)
    assert [(x["kind"], x["target"]) for x in first[1]["follows"] if x["kind"] != "topic"] == expected
    fetch.assert_awaited_once_with(expected[0][1])
    second = await run(diary, 2, [READ, {"action": "save", "interest": "展览", "detail": "新展览开放报名",
                                        "reaction": "想看看报名规则"}, REST], search, fetch)
    assert second[1]["page"]["basis"] == "订阅正文"
    assert (await diary.read()).notes[-1].basis == "订阅正文"
    assert fetch.await_count == 2


async def test_admin_configured_rsshub_reads_only_fixed_routes_and_never_leaks_its_host(diary, monkeypatch):
    import httpx

    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.runtime_config import CONFIGURABLE_FIELDS

    cfg = ScopedConfig(exploration_rsshub_url="http://rsshub:1200/")
    assert "exploration_rsshub_url" not in CONFIGURABLE_FIELDS
    requests = []
    def respond(req):
        requests.append(str(req.url))
        if len(requests) == 1:
            return httpx.Response(200, content=b"<rss><channel/></rss>")
        xml = """<rss><channel>
        <item><link>https://t.bilibili.com/123456789</link><title>一条新动态</title>
        <description>&lt;p&gt;一张新的草图&lt;/p&gt;</description></item>
        <item><link>https://wrong.example/1</link><description>不接受</description></item>
        </channel></rss>"""
        return httpx.Response(200, content=xml.encode())

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    search = AsyncMock(return_value=[{"url": "https://space.bilibili.com/546195/dynamic?from=x"}])
    fetch = AsyncMock()
    opts = {"rsshub": cfg.exploration_rsshub_url}
    await run(diary, 0, [find("创作者"), follow(2), REST], search, fetch, **opts)
    later = await run(diary, 2, [READ, REST], search, fetch, **opts)
    assert requests == ["http://rsshub:1200/bilibili/user/dynamic/546195"] * 2
    assert [x["url"] for x in later[0]["items"]] == ["https://t.bilibili.com/123456789"]
    assert later[1]["page"]["text"] == "一张新的草图"
    assert "rsshub:1200" not in str(later) + (await diary.read()).model_dump_json()
    fetch.assert_not_awaited()


async def test_new_entries_survive_a_model_timeout_and_more_than_six_updates(diary):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary

    def issue(ids):
        entries = "".join(f"<item><guid>{n}</guid><link>{SITE}{n}</link><title>更新{n}</title></item>" for n in ids)
        return doc(f"<rss><channel>{entries}</channel></rss>", SITE + "feed")

    search = AsyncMock(return_value=[{"url": SITE + "feed"}])
    fetch = AsyncMock(side_effect=[issue([0]), issue(range(9, -1, -1)), issue(range(9, -1, -1))])
    await run(diary, 0, [find("周刊"), follow(), REST], search, fetch)
    failed = await run(diary, 2, [TimeoutError()], search, fetch)
    assert len(failed[0]["items"]) == 6
    diary = Diary(diary.path.parent, diary.owner)
    retry = await run(diary, 5, [REST], search, fetch)
    assert retry[0]["items"] == failed[0]["items"]
    end = await run(diary, 6, [REST], search, fetch)
    found = [x["title"] for turn in (retry, end) for x in turn[0]["items"]]
    assert found == [f"更新{n}" for n in range(9, 0, -1)]
    assert not (await diary.read()).inbox


async def test_source_quota_and_cadence_are_visible_to_both_agent_and_admin(diary):
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.roaming import READING
    from nonebot_plugin_ai_groupmate.exploration_ui import render_exploration

    cfg = ScopedConfig(exploration_max_sources=1)
    search = AsyncMock(side_effect=[[{"url": SITE + "old"}], [{"url": SITE + "new"}]])
    fetch = AsyncMock()
    steps = [find("丝网印刷"), follow(minutes=30), find("摄影展"), follow(), REST]
    states = await run(diary, 0, steps, search, fetch, max_sources=cfg.exploration_max_sources)
    assert "follows" in READING
    assert "reschedule" in READING
    assert states[0]["slots"] == 1
    assert states[2]["slots"] == 0
    assert states[2]["sources"][0]["minutes"] == 360
    book = await diary.read()
    assert len(book.sources) == 1
    report = render_exploration([(diary.owner, book)], cfg, "/settings")
    assert "丝网印刷" in report
    assert "360 分钟" in report
    assert "1 / 1" in report


async def test_an_http_rejection_preserves_the_watch_with_status_but_no_payload(diary, monkeypatch):
    import socket

    import httpx

    from nonebot_plugin_ai_groupmate.agent.web_fetch import download_public_url

    client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda req: httpx.Response(412, text="private error body"))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=transport, **kwargs))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", ("1.1.1.1", 443))])
    search = AsyncMock(return_value=[{"url": "https://space.bilibili.com/1234567"}])
    state = await run(diary, 0, [find("独立动画"), follow(), REST], search, download_public_url)
    book = await diary.read()
    assert book.sources[0].error == "http_412"
    assert book.sources[0].needs_baseline
    assert "private error body" not in book.model_dump_json() + str(state)
    assert state[-1]["sources"][0]["error"] == "http_412"
