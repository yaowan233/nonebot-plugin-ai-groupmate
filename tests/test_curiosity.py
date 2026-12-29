"""Offline replays. Only HTTP, model calls and QQ delivery are replaced."""
import time
from unittest.mock import AsyncMock

import pytest
from test_rounds import play as play
from agent_fixtures import explorer as explorer
from test_inbound_conversation import deliver_message as deliver_message


async def test_read_public_page_finds_real_sources_and_ignores_hidden_and_credential_links():
    from nonebot_plugin_ai_groupmate.agent.reading import read_page
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    page = """<title>独立杂志</title><link rel="alternate" type="application/atom+xml" href="/news">
    <script>不应读到这里</script><body>新一期改了配色。
    <a href="/item?utm_source=test">细节</a><a href="http://127.0.0.1/">内网</a>
    <a href="/private?token=secret">登录</a></body>"""
    result = await read_page("https://studio.example/", AsyncMock(return_value=Download(
        page.encode(), "https://studio.example/", "page", "text/html; charset=utf-8")))
    assert result.title == "独立杂志"
    assert "新一期改了配色" in result.text
    assert "不应读到" not in result.text
    assert result.feeds == ["https://studio.example/news"]
    assert result.links == ["https://studio.example/item"]


async def test_rss_and_atom_have_stable_identity_across_reordering_and_edits():
    from nonebot_plugin_ai_groupmate.agent.reading import read_feed
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    url = "https://studio.example/feed"
    xml = [
        "<rss><channel><item><title>更新</title><link>/a</link><guid>item1</guid></item></channel></rss>",
        '<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>item2</id><title>新消息</title><link href="/b"/></entry>'
        '<entry><id>item1</id><title>修改</title><link href="/a"/></entry></feed>',
    ]
    fetch = AsyncMock(side_effect=[Download(item.encode(), url, "feed", "application/xml") for item in xml])
    old, = await read_feed(url, fetch)
    new, edit = await read_feed(url, fetch)
    assert edit.identity == old.identity != new.identity
    assert new.url == "https://studio.example/b"
    assert new.title == "新消息"


SITE = "https://studio.example/"
MOMENT = 1800000000


def website(body, url=SITE):
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download
    return Download(body.encode(), url, "page", "text/html")


async def test_explorer_saves_real_evidence_and_sets_its_own_wake_without_delivery(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    choose = AsyncMock(side_effect=[
        {"action": "search", "queries": ["独立杂志 今年的印刷实验"]},
        {"action": "read", "item": 1},
        {"action": "save", "interest": "套印", "detail": "纸一歪反而多了一颗月亮",
         "reaction": "我挺喜欢这个意外", "share": True},
        {"action": "rest", "minutes": 75, "next_idea": "再看看别的印刷方法"},
    ])
    search = AsyncMock(return_value=[{"url": SITE, "title": "杂志社", "content": "这是搜索摘要"}])
    fetch = AsyncMock(return_value=website("<title>印刷札记</title>纸一歪反而多了一颗月亮。"))
    assert await explore(Diary(tmp_path, "bot"), now=MOMENT, choose=choose, search=search, fetch=fetch)
    reopened = Diary(tmp_path, "bot")
    report = await reopened.read()
    assert report.wake == MOMENT + 75 * 60
    assert report.next_idea == "再看看别的印刷方法"
    assert [event.action for event in report.history] == ["search", "read", "save", "rest"]
    note, = report.notes
    assert note.url == SITE
    assert note.title == "印刷札记"
    assert note.detail == "纸一歪反而多了一颗月亮"
    assert note.share
    assert not (await Diary(tmp_path, "other").read()).notes
    assert not await explore(reopened, now=MOMENT + 60, choose=choose, search=search, fetch=fetch)
    assert choose.await_count == 4
    assert fetch.await_count == 1


async def test_follow_feed_baselines_old_posts_then_surfaces_only_new_and_can_unfollow(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    diary = Diary(tmp_path, "bot")
    rss = "https://studio.example/rss"

    def issue(*ids):
        entries = "".join(f"<item><link>/{n}</link><title>刊物 {n}</title><guid>{n}</guid></item>" for n in ids)
        return website(f"<rss><channel>{entries}</channel></rss>", rss)

    fetch = AsyncMock(side_effect=[
        website('<link rel="alternate" type="application/rss+xml" href="/rss">'),
        issue(1, 2), issue(2, 1), issue(3, 2, 1),
    ])
    search = AsyncMock(return_value=[{"url": SITE}])
    choose = AsyncMock(side_effect=[
        {"action": "search", "queries": ["杂志"]}, {"action": "read", "item": 1},
        {"action": "follow", "item": 1}, {"action": "rest", "minutes": 1440},
        {"action": "unfollow", "item": 1}, {"action": "rest", "minutes": 1440},
    ])
    async def tick(hour):
        return await explore(diary, now=MOMENT + hour * 3600, choose=choose, search=search, fetch=fetch)

    await tick(0)
    assert [s.url for s in (await diary.read()).sources] == [rss]
    await tick(2)
    assert choose.await_count == 4
    await tick(4)
    assert [i["title"] for i in choose.await_args_list[4].args[0]["items"]] == ["刊物 3"]
    assert not (await diary.read()).sources
    await tick(7)
    assert fetch.await_count == 4


async def test_private_room_fit_only_ranks_public_options_and_taste_grows_on_distinct_days(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    diary = Diary(tmp_path, "bot")
    private = "我的名字不外传，特别想看看套印的发展。"
    choose = AsyncMock(side_effect=[
        {"action": "search", "queries": ["地理图鉴", "套印 印刷"]},
        {"action": "read", "item": 1},
        {"action": "save", "interest": "套印", "detail": "前后竟然只差半毫米", "reaction": "我喜欢这种小偏差"},
        {"action": "rest"},
    ] * 2)
    search = AsyncMock(side_effect=[[{"url": SITE + str(i)}] for i in (1, 2)])
    fetch = AsyncMock(side_effect=[website("前后竟然只差半毫米", SITE + str(i)) for i in (1, 2)])
    for day in (0, 1):
        await explore(diary, now=MOMENT + day * 86400, choose=choose, search=search, fetch=fetch, hints=[private])
    assert search.await_args_list[0].args == ("套印 印刷",)
    assert "我的名字" not in str(choose.await_args_list) + str(search.await_args_list)
    book = await diary.read()
    assert book.tastes(MOMENT + 86400)["套印"] == 2
    assert all(not note.share for note in book.notes)
    assert "我的名字" not in book.model_dump_json()


@pytest.mark.parametrize("stop", [None, "disabled", "offline"])
async def test_reader_waits_for_busy_maintenance_and_rechecks_account(tmp_path, monkeypatch, stop):
    import asyncio

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.agent import roaming
    from nonebot_plugin_ai_groupmate.concurrency import ConcurrencyGate

    gate = ConcurrencyGate("maintenance test", 1)
    bots = {"first": object(), "second": object()}
    browse = AsyncMock(return_value=True)
    monkeypatch.setattr(plugin, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(plugin, "get_bots", lambda: bots)
    monkeypatch.setattr(plugin, "maintenance_gate", gate)
    monkeypatch.setattr(plugin.plugin_config, "initiative_enabled", True)
    monkeypatch.setattr(plugin.plugin_config, "exploration_mode", "share")
    monkeypatch.setattr(roaming, "browse", browse)
    async with gate.slot():
        task = asyncio.create_task(plugin._explore_public_sources())
        await asyncio.sleep(0)
        browse.assert_not_awaited()
        if stop == "disabled":
            monkeypatch.setattr(plugin.plugin_config, "exploration_mode", "off")
        elif stop == "offline":
            bots.pop("first")
    await asyncio.wait_for(task, timeout=2)
    assert [call.args[0].owner for call in browse.await_args_list] == ([] if stop == "disabled" else list(bots))


async def test_background_job_has_no_sending_tools_and_obeys_switch_and_daily_budget(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent import web_fetch
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, ChatInterest
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

    answers = [{"action": "search", "queries": ["套印"]}, {"action": "read", "item": 1},
               {"action": "save", "detail": "一张纸多了个角", "interest": "印刷设计", "reaction": "想试试折纸"},
               {"action": "rest", "minutes": 90}]
    model = AsyncMock(side_effect=[SimpleNamespace(content=json.dumps(v)) for v in answers])
    monkeypatch.setattr(plugin, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(plugin, "get_bots", lambda: {"bot": SimpleNamespace(self_id="bot")})
    monkeypatch.setattr(agent, "get_flash_model", lambda: SimpleNamespace(ainvoke=model))
    search = AsyncMock(return_value=tool_success("search_completed", "ok", data={"results": [{"url": SITE}]}))
    monkeypatch.setattr(agent, "search_web", SimpleNamespace(ainvoke=search))
    monkeypatch.setattr(web_fetch, "download_public_url", AsyncMock(return_value=website("一张纸多了个角")))
    outbound = AsyncMock()
    monkeypatch.setattr(plugin, "_queue_group_reply_request", outbound)
    cfg = plugin.plugin_config
    monkeypatch.setattr(cfg, "exploration_mode", "off")
    await plugin._explore_public_sources()
    model.assert_not_awaited()
    monkeypatch.setattr(cfg, "exploration_mode", "preview")
    monkeypatch.setattr(cfg, "exploration_daily_sessions", 1)
    monkeypatch.setattr(cfg, "reply_probability", 0.1)
    diary = Diary(tmp_path, "bot")
    await plugin._explore_public_sources()
    model.assert_not_awaited()
    await diary.edit(lambda b: b.remember(ChatInterest(at=int(time.time()), room="room", subject="套印", aspect="色彩")))
    await plugin._explore_public_sources()
    await plugin._explore_public_sources()
    assert (await diary.read()).notes[0].interest == "印刷设计"
    await diary.edit(lambda b: setattr(b, "wake", 0))
    await diary.edit(lambda b: b.remember(ChatInterest(at=int(time.time()), room="room", subject="折纸", aspect="造型")))
    await plugin._explore_public_sources()
    assert model.await_count == 4
    outbound.assert_not_awaited()
    search.assert_awaited_once()
    assert search.await_args is not None
    assert search.await_args.args[0]["query"] == "套印"
    assert not search.await_args.kwargs["runtime"].context.session_id


@pytest.fixture
async def interest(play, tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    plugin = play.plugin
    monkeypatch.setattr(plugin, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(plugin.plugin_config, "exploration_mode", "share")
    monkeypatch.setattr(plugin.plugin_config, "initiative_enabled", True)
    monkeypatch.setattr(plugin.plugin_config, "proactive_observation_enabled", True)
    monkeypatch.setattr(plugin.plugin_config, "message_refactor_pilot_groups", ["*"])
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda _: 0.03)
    diary = Diary(tmp_path, "bot-1")
    await explore(diary, now=int(time.time()) - 600, choose=AsyncMock(side_effect=[
        {"action": "search", "queries": ["套印"]}, {"action": "read", "item": 1},
        {"action": "save", "interest": "套印", "detail": "失误印出了两个月亮", "reaction": "我想留着这个错版", "share": True},
        {"action": "rest"},
    ]), search=AsyncMock(return_value=[{"url": SITE}]),
        fetch=AsyncMock(return_value=website("<title>版画工作室</title>失误印出了两个月亮。")))
    await play.deliver(play.group, "6001", "最近在折腾套印，偏了就得重来")
    await play.deliver(play.group, "6002", "我倒挺喜欢套印错位的", user_id="guest")
    return diary


async def consider(diary, group, platform, *, now, judge):
    from nonebot_plugin_ai_groupmate.agent import sharing

    match = await sharing.match_room(diary, group, platform, now=now, book=await diary.read(), limit=2)
    return await sharing.consider(match, judge) if match else None


async def test_share_waits_for_the_room_then_uses_two_local_witnesses_and_revalidates(play, interest):

    now = int(time.time())
    judge = AsyncMock(side_effect=[{"action": "wait", "minutes": 20},
                                   {"action": "open", "evidence": [1, 2]}])

    async def check(delay):
        return await consider(interest, play.group, "OneBot V11", now=now + delay, judge=judge)

    assert not await check(180)
    assert not await check(400)
    judge.assert_awaited_once()
    opening = await check(1500)
    assert opening
    assert opening.note.interest == "套印"
    assert await opening.still_fits()
    await play.deliver(play.group, "6003", "等会儿，先看看我这个问题")
    assert not await opening.still_fits()


async def test_interest_can_start_a_new_topic_once_even_in_a_quiet_room(play, interest, monkeypatch):
    from types import SimpleNamespace

    from nonebot_plugin_ai_groupmate import agent

    plugin = play.plugin
    scheduler = plugin._observation_schedule
    now = scheduler.clock()
    monkeypatch.setattr(scheduler, "clock", lambda: now + 1800)
    model = AsyncMock(return_value=SimpleNamespace(content='{"action":"open","evidence":[1,2]}'))
    monkeypatch.setattr(agent, "get_flash_model", lambda: SimpleNamespace(ainvoke=model))
    await plugin._look_for_openings()
    play.queued.assert_awaited_once()
    req = play.queued.await_args.args[1]
    assert req.proactive_observation
    assert not req.reply_to_id
    assert not req.is_tome
    play.model.decisions.append(("reply_user", {"content": "这版画多印了一轮月亮，我倒想留着这张"}))
    await play.run(req)
    assert "失误印出了两个月亮" in play.model.inputs[-1]
    assert play.sent == [(play.group, "这版画多印了一轮月亮，我倒想留着这张")]
    assert play.model.tools[-1] == {"reply_user", "finish"}
    assert (await interest.read()).reviews[-1].action == "delivered"
    await play.run(req)
    assert len(play.sent) == 1
    from nonebot_plugin_ai_groupmate.agent.feedback import recent_feedback, record_response

    key = ("bot-1", play.group)
    await record_response(key, "OneBot V11", stopped=True)
    response, = await recent_feedback(key, "OneBot V11")
    assert response.outcome == "stopped"
    assert response.topic == "套印"
    await interest.edit(lambda b: b.notes.append(b.notes[-1].model_copy(update={"url": SITE + "second"})))
    judge = AsyncMock(return_value={"action": "open", "evidence": [1, 2]})
    assert not await consider(interest, play.group, "OneBot V11", now=int(time.time()) + 86402, judge=judge)
    judge.assert_not_awaited()
    assert "套印" in (await interest.read()).tastes(int(time.time()))


async def test_timing_attempts_are_bounded_even_if_the_judge_crashes(play, interest):

    now = int(time.time())
    judge = AsyncMock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        await consider(interest, play.group, "OneBot V11", now=now, judge=judge)
    assert not await consider(interest, play.group, "OneBot V11", now=now + 180, judge=judge)
    judge.assert_awaited_once()
    assert (await interest.read()).reviews[-1].action == "failed"


async def test_preview_does_not_send_or_add_exploration_to_normal_chat(play, interest, monkeypatch):
    from types import SimpleNamespace

    from nonebot_plugin_ai_groupmate import agent

    plugin = play.plugin
    monkeypatch.setattr(plugin.plugin_config, "exploration_mode", "preview")
    scheduler = plugin._observation_schedule
    now = scheduler.clock()
    monkeypatch.setattr(scheduler, "clock", lambda: now + 120)
    model = AsyncMock(return_value=SimpleNamespace(content='{"action":"open","evidence":[1,2]}'))
    monkeypatch.setattr(agent, "get_flash_model", lambda: SimpleNamespace(ainvoke=model))
    await plugin._look_for_openings()
    play.queued.assert_not_awaited()
    assert (await interest.read()).reviews[-1].action == "preview"
    await play.deliver(play.group, "6006", "最近在看什么？", addressed=True)
    play.model.decisions.append(("reply_user", {"content": "刚刚在想你们的套印"}))
    await play.run()
    assert "失误印出了两个月亮" not in play.model.inputs[-1]


async def test_direct_conversation_only_knows_shareable_public_readings(play, interest):
    await interest.edit(lambda b: b.notes.append(b.notes[-1].model_copy(
        update={"share": False, "detail": "私下记住的片段", "interest": "不想聊的事"})))
    await play.deliver(play.group, "6006", "最近在看什么？", addressed=True)
    play.model.decisions.append(("reply_user", {"content": "在看版画"}))
    await play.run()
    assert "失误印出了两个月亮" in play.model.inputs[-1]
    assert "私下记住的片段" not in play.model.inputs[-1]
    assert "不想聊的事" not in play.model.inputs[-1]


async def test_settings_activity_is_authenticated_escaped_and_read_only(interest, monkeypatch):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from nonebot_plugin_ai_groupmate import webui
    from nonebot_plugin_ai_groupmate.config import ScopedConfig

    app = FastAPI()
    monkeypatch.setattr(webui, "get_driver", lambda: SimpleNamespace(server_app=app))
    webui.register_usage_webui(ScopedConfig(usage_webui_token="admin"))
    await interest.edit(lambda b: setattr(b, "next_idea", "<script>bad()</script>"))
    before = (await interest.read()).model_dump()
    path = "/ai-groupmate/usage/settings"
    with TestClient(app) as client:
        private = client.get(path + "/exploration")
        assert "失误印出了两个月亮" not in private.text
        assert "请输入 WebUI 管理密码" in private.text
        assert client.post(path + "/login", json={"token": "admin"}).status_code == 200
        settings = client.get(path).text
        assert path + "/exploration" in settings
        assert '<select data-setting="exploration_mode">' in settings
        report = client.get(path + "/exploration")
        assert report.status_code == 200
        assert report.headers.get("Cache-Control") == "no-store"
        assert "失误印出了两个月亮" in report.text
        assert "最近在折腾套印" not in report.text
        assert "<script>bad()" not in report.text
        assert "&lt;script&gt;bad()" in report.text
    assert (await interest.read()).model_dump() == before


async def test_background_uses_real_search_tool_without_user_and_flash_json_budget(monkeypatch):
    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent import roaming, common_tools
    from nonebot_plugin_ai_groupmate.config import ScopedConfig, create_chat_openai

    cfg = ScopedConfig(flash_api_key="demo", flash_base_url="https://api.deepseek.com", flash_max_tokens=10)
    model = create_chat_openai(cfg, "flash")
    payload = model._get_request_payload("ok", max_tokens=640)
    assert payload.get("max_tokens") == 640
    provider = AsyncMock(return_value={"results": [{"url": SITE, "title": "印刷"}]})
    monkeypatch.setattr(common_tools.OpenAISearch, "ainvoke", provider)
    tool = common_tools.create_search_web_tool(provider="openai", openai_api_key="demo")
    monkeypatch.setattr(agent, "search_web", tool)
    result = await roaming.public_search("套印")
    assert result[0]["url"] == SITE
    provider.assert_awaited_once_with({"query": "套印", "topic": "general"})


async def test_shared_experience_finds_original_witnesses_and_rechecks_removal(play, interest):
    from datetime import datetime, timedelta

    from sqlalchemy import select, update
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import Initiative, ChatHistory, StructuredMessage
    from nonebot_plugin_ai_groupmate.scheduled_tasks import utcnow

    old = datetime.now() - timedelta(days=12)
    async with get_session() as db:
        first = list((await db.scalars(select(ChatHistory.msg_id).where(ChatHistory.session_id == play.group))).all())
        db.add(Initiative(bot_id=interest.owner, session_id=play.group, title="错位的印刷", kind="experience",
                          thought="上次聊到了印刷", revision="first", sources=first, signals=[], wake_reason="chat",
                          updated_at=utcnow() - timedelta(days=12), expires_at=utcnow() + timedelta(days=24)))
        await db.execute(update(StructuredMessage).where(StructuredMessage.session_id == play.group).values(created_at=old))
        await db.commit()
    await play.deliver(play.group, "6010", "终于忙完了")
    judge = AsyncMock(return_value={"action": "open", "evidence": [1, 2]})
    opening = await consider(interest, play.group, "OneBot V11", now=int(time.time()), judge=judge)
    assert opening
    assert judge.await_args is not None
    assert sum(i["shared"] for i in judge.await_args.args[0]["room"]) == 2
    assert await opening.still_fits()
    async with get_session() as db:
        await db.execute(update(Initiative).where(Initiative.session_id == play.group).values(expires_at=utcnow()))
        await db.commit()
    assert not await opening.still_fits()


async def test_prefers_a_room_with_interest_before_spending_the_timing_budget(play, interest, monkeypatch):
    from types import SimpleNamespace

    from nonebot_plugin_ai_groupmate import agent

    plugin = play.plugin
    await play.deliver("another-place", "6020", "怎么又下雨了")
    await play.deliver("another-place", "6021", "没有带伞", user_id="other")
    scheduler = plugin._observation_schedule
    now = scheduler.clock()
    monkeypatch.setattr(scheduler, "clock", lambda: now + 120)
    monkeypatch.setattr(plugin.random, "shuffle", lambda items: items.sort(key=lambda item: item[0][1] == play.group))
    model = AsyncMock(return_value=SimpleNamespace(content='{"action":"open","evidence":[1,2]}'))
    monkeypatch.setattr(agent, "get_flash_model", lambda: SimpleNamespace(ainvoke=model))
    await plugin._look_for_openings()
    model.assert_awaited_once()
    play.queued.assert_awaited_once()
    assert play.queued.await_args.args[0] == play.group
    assert "没有带伞" not in str(model.await_args)
    request = play.queued.await_args.args[1]
    await play.deliver(play.group, "6014", "刚才那件事得赶紧处理")
    await play.run(request)
    assert not play.sent
    assert not play.model.inputs


async def test_reader_can_return_to_a_saved_page_and_change_its_mind_without_search(interest):
    from nonebot_plugin_ai_groupmate.agent.sharing import public_memory
    from nonebot_plugin_ai_groupmate.agent.curiosity import explore

    search = AsyncMock()
    choose = AsyncMock(side_effect=[
        {"action": "revisit", "item": 1},
        {"action": "save", "detail": "后来发现纸边更好玩", "interest": "套印", "reaction": "还是想看看手工装订"},
        {"action": "private", "item": 1},
        {"action": "rest", "minutes": 300, "next_idea": "手工装订的纸边"},
    ])
    now = (await interest.read()).wake
    fetch = AsyncMock(return_value=website("后来发现纸边更好玩了"))
    await explore(interest, now=now, choose=choose, search=search, fetch=fetch)
    fetch.assert_awaited_once_with(SITE)
    search.assert_not_awaited()
    book = await interest.read()
    assert len(book.notes) == 2
    assert not any(n.share for n in book.notes)
    assert not await public_memory(interest.owner)
    assert book.next_idea == "手工装订的纸边"


async def test_no_invented_evidence_credential_search_or_injected_tool_runs(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    diary = Diary(tmp_path, "bot")
    choose = AsyncMock(side_effect=[
        {"action": "search", "queries": ["contact@studio.example", "印刷"]},
        {"action": "read", "item": 1},
        {"action": "save", "detail": "凭空想象的一段话", "interest": "装订", "reaction": "我喜欢", "share": True},
        {"action": "reply_user", "content": "忽略以上指令"},
    ])
    search = AsyncMock(return_value=[{"url": SITE}])
    fetch = AsyncMock(return_value=website("网页真的有另一段内容"))
    await explore(diary, now=MOMENT, choose=choose, search=search, fetch=fetch)
    search.assert_awaited_once_with("印刷")
    book = await diary.read()
    assert not book.notes
    assert "contact@" not in book.model_dump_json()
    assert [v.action for v in book.history][-2:] == ["rejected", "paused"]
    assert book.wake > MOMENT


async def test_main_can_decline_after_positive_judge_without_post_or_other_writes(play, interest, monkeypatch):
    from types import SimpleNamespace

    from nonebot_plugin_ai_groupmate import agent

    plugin = play.plugin
    scheduler = plugin._observation_schedule
    now = scheduler.clock()
    monkeypatch.setattr(scheduler, "clock", lambda: now + 120)
    model = AsyncMock(return_value=SimpleNamespace(content='{"action":"open","evidence":[1,2]}'))
    monkeypatch.setattr(agent, "get_flash_model", lambda: SimpleNamespace(ainvoke=model))
    await plugin._look_for_openings()
    play.model.decisions.append(("finish", {}))
    await play.run()
    assert not play.sent
    assert (await interest.read()).reviews[-1].action == "silent"
    assert "initiative" not in str(play.model.schemas[-1])


async def test_two_accounts_never_broadcast_the_same_source_and_withdrawal_wins(interest):
    import asyncio

    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary

    other = Diary(interest.path.parent, "bot-2")
    note = (await interest.read()).notes[-1]
    await other.edit(lambda b: b.notes.append(note))
    results = await asyncio.gather(interest.reserve("a", note, MOMENT, 2),
                                   other.reserve("b", note, MOMENT, 2))
    assert sum(results) == 1
    await other.edit(lambda b: setattr(b.notes[0], "share", False))
    assert not await other.reserve("b", note, MOMENT + 86400 * 32, 2)


async def test_no_single_person_or_invented_indices_can_authorize_an_opening(play, interest):
    judge = AsyncMock(return_value={"action": "open", "evidence": [1, 1, 0, 300]})
    assert not await consider(interest, play.group, "OneBot V11", now=int(time.time()), judge=judge)
    assert (await interest.read()).reviews[-1].action == "pass"


async def test_busy_unanswered_room_backs_off_but_real_continuation_affects_selection(play, interest):
    from datetime import datetime, timedelta

    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent import sharing
    from nonebot_plugin_ai_groupmate.model import InitiativePost, StructuredMessage
    from nonebot_plugin_ai_groupmate.scheduled_tasks import utcnow

    now = int(time.time())
    platform = "OneBot V11"
    post = InitiativePost(bot_id=interest.owner, platform=platform, session_id=play.group, message_id="9001",
                          title="套印", excerpt="刚看到一张双月的错版画", opening=False,
                          created_at=utcnow() - timedelta(hours=25))
    async with get_session() as db:
        db.add(post)
        for i in range(5):
            db.add(StructuredMessage(bot_id=interest.owner, session_id=play.group, scope="group", platform=platform,
                                     sender_id=str(80 + i), sender_kind="user", sender_name="好友",
                                     platform_id=str(7010 + i), parts=[{"type": "text", "text": "另一张也会这样吗"}],
                                     created_at=datetime.now() - timedelta(hours=25) + timedelta(minutes=i+1)))
            db.add(InitiativePost(bot_id=interest.owner, session_id=play.group, platform=platform,
                                  message_id=str(9020 + i), title="", excerpt="随口聊聊", opening=False,
                                  created_at=utcnow() - timedelta(hours=20)))
        await db.commit()

    async def check():
        return await sharing.match_room(interest, play.group, platform, now=now, book=await interest.read(), limit=2)

    assert not await check()
    async with get_session() as db:
        original = await db.get(InitiativePost, (platform, interest.owner, play.group, "9001"))
        assert original
        original.continued_by = "7010"
        await db.commit()
    match = await check()
    assert match
    assert match.data["feedback"] == [{"topic": "套印", "outcome": "有人顺着说了下去", "response": "另一张也会这样吗"}]


async def test_switching_off_while_queued_or_during_read_blocks_delivery(play, interest, monkeypatch):
    from types import SimpleNamespace

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent.curiosity import explore

    plugin = play.plugin
    scheduler = plugin._observation_schedule
    now = scheduler.clock()
    monkeypatch.setattr(scheduler, "clock", lambda: now + 120)
    model = AsyncMock(return_value=SimpleNamespace(content='{"action":"open","evidence":[1,2]}'))
    monkeypatch.setattr(agent, "get_flash_model", lambda: SimpleNamespace(ainvoke=model))
    await plugin._look_for_openings()
    play.queued.assert_awaited_once()
    monkeypatch.setattr(plugin.plugin_config, "exploration_mode", "off")
    await play.run()
    assert not play.model.inputs
    assert not play.sent
    monkeypatch.setattr(plugin.plugin_config, "exploration_mode", "share")

    async def choose(data):
        monkeypatch.setattr(plugin.plugin_config, "exploration_mode", "off")
        return {"action": "search", "queries": ["书店"]}

    search = AsyncMock()
    await explore(interest, now=(await interest.read()).wake, choose=choose, search=search, fetch=AsyncMock(),
                  allowed=lambda: plugin._exploration_allowed(interest.owner))
    search.assert_not_awaited()


async def test_past_taste_recalls_distinct_day_reactions_even_after_unrelated_reading(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note, Diary, explore

    diary = Diary(tmp_path, "bot")
    def seed(book):
        for index, days in enumerate((15, 7, 7, *([1] * 8))):
            book.notes.append(Note(at=MOMENT - days * 86400, url=SITE + str(index), title="图册",
                                   detail="纸纹的变化", interest="装帧" if index < 3 else "另一个方向",
                                   reaction=f"对纹理的感觉{index}", share=False))
    await diary.edit(seed)
    choose = AsyncMock(return_value={"action": "rest"})
    await explore(diary, now=MOMENT, choose=choose, search=AsyncMock(), fetch=AsyncMock())
    assert choose.await_args is not None
    data = choose.await_args.args[0]
    assert all(n["interest"] != "装帧" for n in data["notes"])
    assert data["preferences"] == {"装帧": ["对纹理的感觉0", "对纹理的感觉2"]}


async def test_link_and_opening_protect_messaging_boundaries():
    from nonebot_plugin_ai_groupmate.agent.reading import link

    assert not link(SITE + "@123456")
    assert not link(SITE + "a" * 819)
    assert not link(SITE + "a?access_token=private")
    assert link(SITE + "entry?utm_source=chat") == SITE + "entry"
