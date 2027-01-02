"""The room supplies the starting question, never private text for a web query."""
import time
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

TOPIC = {"subject": "天文摄影", "aspect": "星轨曝光"}
OTHER = "机械打字机 收藏"
LINKED = "天文摄影 星轨曝光 堆栈"
REST = {"action": "rest", "minutes": 30}


async def saved(diary, now, *, group="room-hobby", subject="天文摄影", aspect="星轨曝光"):
    from nonebot_plugin_ai_groupmate.agent.curiosity import ChatInterest
    from nonebot_plugin_ai_groupmate.agent.exploration_topics import _room

    item = ChatInterest(at=now, room=_room(group), subject=subject, aspect=aspect)
    await diary.edit(lambda book: book.remember(item))
    return item


async def test_browsing_can_choose_a_picture_but_only_save_observed_detail(tmp_path, monkeypatch):
    import base64
    import json
    import socket
    from io import BytesIO
    from types import SimpleNamespace

    import httpx
    from PIL import Image
    from test_image_generation import png
    from langchain_core.messages import AIMessage

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.roaming import browse
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary

    now = int(time.time())
    diary = Diary(tmp_path, "reader-private")
    await saved(diary, now)
    caption = "搜索摘要里的流星雨"
    observed = "星轨在山腰断开"
    entries = [
        {"action": "search", "medium": "image", "queries": [OTHER]},
        {"action": "search", "medium": "image", "queries": [LINKED]},
        {"action": "read", "item": 2},
        {"action": "save", "interest": "星轨", "detail": caption, "reaction": "这只是搜索描述"},
        {"action": "save", "interest": "星轨", "detail": observed, "reaction": "我喜欢这个留白", "taste": "like"},
        REST,
    ]
    chat = AsyncMock(return_value=AIMessage(content=observed))
    planner = AsyncMock(side_effect=[AIMessage(content=json.dumps(entry)) for entry in entries])
    monkeypatch.setattr(agent, "get_flash_model", lambda: SimpleNamespace(ainvoke=planner))
    monkeypatch.setattr(agent, "get_chat_model", lambda: SimpleNamespace(ainvoke=chat))
    requests = []

    def respond(request):
        requests.append(request)
        if request.method == "GET":
            color = "navy" if request.url.path == "/2.png" else "red"
            return httpx.Response(200, content=png(color), headers={"content-type": "image/png"})
        return httpx.Response(200, json={"status": "completed", "output": [
            {"type": "web_search_call", "status": "completed", "results": [
                {"type": "image_result", "image_url": f"https://photos.example/{i}.png",
                 "source_website_url": f"https://gallery.example/page/{i}", "caption": caption} for i in (1, 2)
            ]}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(2, 1, 6, "", ("8.8.8.8", 443))])
    config = ScopedConfig(openai_search_api_key="test-only", exploration_daily_media=1)
    assert await browse(diary, config, now=now, allowed=lambda: True, room_allowed=lambda _: True)
    assert (requests[0].method, requests[0].url.path) == ("POST", "/v1/responses")
    assert sorted((r.method, r.url.path) for r in requests[1:]) in (
        [("GET", "/2.png")], [("GET", "/1.png"), ("GET", "/2.png")],
    )
    chat.assert_awaited_once()
    assert chat.await_args is not None
    image = chat.await_args.args[0][-1].content[-1]["image_url"]["url"]
    with Image.open(BytesIO(base64.b64decode(image.split(",")[1]))) as shown:
        red, _, blue = shown.getpixel((0, 0))
        assert blue > red
    assert json.loads(requests[0].content)["input"] == LINKED
    assert "reader-private" not in str(requests[0].content) + str(chat.await_args)
    assert "data:image/jpeg;base64," in str(chat.await_args)
    report = await diary.read()
    assert report.media_attempts == 1 and len(report.notes) == 1
    note = report.notes[0]
    assert note.detail == observed and note.url == "https://gallery.example/page/2"
    assert "图片" in note.basis and "模型辨识" in note.basis and caption not in note.model_dump_json()
    assert not note.share and note.taste == "like"


async def test_no_media_budget_disables_autonomous_image_queries_but_leaves_web_available(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    now = int(time.time())
    diary = Diary(tmp_path, "reader-plain")
    await saved(diary, now)
    choices = AsyncMock(side_effect=[
        {"action": "search", "medium": "image", "queries": [LINKED]},
        {"action": "search", "queries": [LINKED]}, REST,
    ])
    images, web = AsyncMock(), AsyncMock(return_value=[])
    await explore(diary, now=now, choose=choices, search=web, search_images=images,
                  fetch=AsyncMock(), perceive=AsyncMock(), daily_media=0, room_allowed=lambda _: True)
    assert not choices.await_args_list[0].args[0]["can_search_images"]
    images.assert_not_awaited()
    web.assert_awaited_once_with(LINKED)
    assert (await diary.read()).media_attempts == 0


async def test_real_browse_starts_from_one_conversation_then_can_branch(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import roaming
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note, Diary
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    now = int(time.time())
    owner = "reader-primary"
    diary = Diary(tmp_path, owner)
    await saved(diary, now - 1)
    disabled = await saved(diary, now, group="room-off", subject="封面设计", aspect="字体排版")
    await saved(Diary(tmp_path, "other"), now, subject="陆地航行", aspect="能源消耗")

    def old(book):
        book.notes = [Note(at=now-day*86400, url="https://example.org", title="打字机", detail="键帽的排列",
                           interest="机械打字机", reaction="还想看", share=True) for day in range(1, 5)]
    await diary.edit(old)
    decisions = AsyncMock(side_effect=[
        {"action": "search", "queries": [OTHER]},
        {"action": "search", "queries": [OTHER, LINKED], "look_for": "想看看逐张叠加会留下什么痕迹"},
        {"action": "read", "item": 1},
        {"action": "search", "queries": ["传感器的热噪声"]}, REST,
    ])
    planner = AsyncMock(return_value={"topics": [TOPIC]})

    async def decide(policy, data):
        return await (decisions(data) if policy == roaming.READING else planner(data))

    url = "https://camera.example/1"
    search = AsyncMock(return_value=[{"url": url, "title": "夜空的亮点"}])
    fetch = AsyncMock(return_value=Download("<title>夜空的亮点</title>传感器的热噪声也会留下亮点。".encode(), url, "page", "text/html"))
    monkeypatch.setattr(roaming.web_fetch, "download_public_url", fetch)
    monkeypatch.setattr(roaming, "decide", decide)
    monkeypatch.setattr(roaming, "public_search", search)
    assert await roaming.browse(diary, ScopedConfig(), now=now, allowed=lambda: True, room_allowed=lambda r: r != disabled.room)
    assert [c.args[0] for c in search.await_args_list] == [LINKED, "传感器的热噪声"]
    assert "热噪声" in decisions.await_args_list[3].args[0]["page"]["text"]
    assert not decisions.await_args_list[3].args[0]["starting_points"]
    planner.assert_not_awaited()
    assert "封面设计" not in str(decisions.await_args_list)
    assert "陆地航行" not in str(decisions.await_args_list)
    view = decisions.await_args_list[0].args[0]
    assert view["starting_points"] == [{"subject": "天文摄影", "aspect": "星轨曝光"}]
    report = await diary.read()
    assert [v.guided for v in report.history if v.action == "search"] == [True, False]
    from nonebot_plugin_ai_groupmate.exploration_ui import render_exploration
    page = render_exploration([(owner, report)], ScopedConfig(), "/settings")
    assert "从群聊兴趣出发" in page
    assert "想看看逐张叠加" in page
    assert "阳台" not in page
    assert "room-hobby" not in page
    outside = str(decisions.await_args_list) + str(search.await_args_list) + report.model_dump_json()
    assert not any(word in outside for word in ("阳台", "单张", "room-hobby", "不应泄露", "secretABC"))


@pytest.mark.parametrize("bad", [
    {"evidence": [1, 1]}, {"subject": "深海热泉"}, {"subject": "天文摄影怪"},
    {"subject": "阳台"}, {"aspect": "星轨@某人"}, {"aspect": "星轨123456789"},
    {"aspect": "星轨怎么控制曝光"}, {"aspect": "天文摄影"}, {"aspect": "星轨.网址"},
    {"aspect": "阳台访客"}, {"aspect": "自动搜寻"},
])
def test_no_invented_support_identifiers_or_copied_phrases(bad):
    from nonebot_plugin_ai_groupmate.agent.exploration_topics import grounded

    assert not grounded({**TOPIC, **bad}, "天文摄影拍星轨怎么控制曝光，我家阳台太亮了", "短曝光叠加试试看", ["阳台"])


async def test_no_scheduled_mining_or_fallback_to_an_old_idea(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import roaming
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary

    now = int(time.time())
    diary = Diary(tmp_path, "old")
    await diary.edit(lambda b: setattr(b, "next_idea", "过去凭空想出的题目"))
    choose, search = AsyncMock(), AsyncMock()
    monkeypatch.setattr(roaming, "decide", choose)
    monkeypatch.setattr(roaming, "public_search", search)
    for enabled in (True, False, True):
        if not enabled:
            await saved(diary, now)
        assert not await roaming.browse(diary, ScopedConfig(), now=now, allowed=lambda: True, room_allowed=lambda _: enabled)
        now += 8 * 86400
    choose.assert_not_awaited()
    search.assert_not_awaited()
    assert (await diary.read()).sessions == 0


async def test_chat_during_browsing_is_not_overwritten_or_sent_to_the_current_reader(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    now = 20000 * 86400
    diary = Diary(tmp_path, "reader")
    await saved(diary, now - 1)

    async def search(query):
        await saved(Diary(tmp_path, "reader"), now + 3, group="new", subject="古琴", aspect="泛音")
        return []

    choose = AsyncMock(side_effect=[{"action": "search", "queries": [LINKED]}, {"action": "rest", "minutes": 1440, "next_idea": "无依据的方向"}])
    await explore(diary, now=now, choose=choose, search=search, fetch=AsyncMock(), room_allowed=lambda _: True)
    assert "古琴" not in str(choose.await_args_list)
    updated = await diary.read()
    assert updated.wake <= now + 1800
    assert not updated.next_idea
    next_topic = updated.next_interest(now + 1800, lambda _: True)
    assert next_topic is not None
    assert next_topic.subject == "古琴"
    assert len(updated.interests) == 2


async def test_disabling_room_during_the_decision_blocks_the_actual_search(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import exploration_topics as topics
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    now = int(time.time())
    diary = Diary(tmp_path, "bot")
    await saved(diary, now)
    probabilities = {"room-hobby": 0.1}
    monkeypatch.setattr(topics, "group_reply_overrides", lambda: probabilities)

    async def choose(data):
        probabilities["room-hobby"] = 0
        return {"action": "search", "queries": [LINKED]}

    search = AsyncMock()
    assert await explore(diary, now=now, choose=choose, search=search, fetch=AsyncMock(), room_allowed=topics.room_enabled)
    search.assert_not_awaited()
    assert not (await diary.read()).next_interest(now + 86400, topics.room_enabled)


async def test_recent_topics_are_bounded_deduplicated_and_expire(tmp_path):
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.exploration_ui import render_exploration
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary

    now = int(time.time())
    diary = Diary(tmp_path, "reader")
    await saved(diary, now - 100, group="other")
    for i in range(7):
        await saved(diary, now - 10 + i, group="busy", subject=f"技术{i}", aspect="用法")
    await saved(diary, now, group="busy", subject="技术6", aspect="用法")
    report = await diary.read()
    assert [i.subject for i in report.interests] == ["天文摄影", "技术4", "技术5", "技术6"]
    page = render_exploration([("reader", report)], ScopedConfig(), "/settings")
    assert "聊天时想看的东西" in page
    assert "星轨曝光" in page
    assert report.interests[0].room not in page
    assert not report.next_interest(now + 7 * 86400, lambda _: True)


@pytest.mark.parametrize("failed", [True, False])
async def test_a_failed_search_can_retry_once_and_an_intentional_stop_is_final(tmp_path, failed):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    now = 20000 * 86400
    diary = Diary(tmp_path, "reader")
    await saved(diary, now)
    search = AsyncMock(side_effect=TimeoutError())
    choose = AsyncMock(return_value={"action": "search", "queries": [LINKED]} if failed else REST)
    for step in range(3):
        ran = await explore(diary, now=now + step * 4 * 3600, choose=choose, search=search, fetch=AsyncMock(), room_allowed=lambda _: True)
        assert ran == (step == 0 or step == 1 and failed)
    assert search.await_count == (2 if failed else 0)
    assert not (await diary.read()).interests


async def test_subscription_has_to_be_read_before_it_can_inspire_a_new_query(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    now = 20000 * 86400
    diary = Diary(tmp_path, "reader")
    url = "https://camera.example/update"
    await diary.edit(lambda b: b.inbox.append({"source": "feed", "received": now, "url": url, "title": "相机"}))
    choose = AsyncMock(side_effect=[
        {"action": "search", "queries": [OTHER]}, {"action": "read", "item": 1},
        {"action": "search", "queries": [LINKED]}, REST,
    ])
    fetch = AsyncMock(return_value=Download("<title>相机</title>天文摄影的星轨曝光".encode(), url, "page", "text/html"))
    search = AsyncMock(return_value=[])
    await explore(diary, now=now, choose=choose, search=search, fetch=fetch, room_allowed=lambda _: True)
    search.assert_awaited_once_with(LINKED)
    assert not choose.await_args_list[0].args[0]["has_read"]
    assert choose.await_args_list[2].args[0]["has_read"]


async def test_share_needs_support_for_the_specific_discovery_not_coincidental_words(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import sharing
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note, Diary

    now = int(time.time())
    diary = Diary(tmp_path, "reader")
    note = Note(at=now, url="https://example.org", title="野生动物迁徙新模式", interest="动物迁徙",
                detail="沿海岸线北上", reaction="真有趣", share=True)
    await diary.edit(lambda book: book.notes.append(note))
    lines = [sharing.Line(i, str(i), msg, datetime.now(), False, False) for i, msg in enumerate(
        ["这游戏里的动物建模好看", "试试夜间模式", "节能模式更好"], 1)]
    monkeypatch.setattr(sharing, "_room", AsyncMock(return_value=(lines, 3)))
    monkeypatch.setattr(sharing, "recent_feedback", AsyncMock(return_value=[]))

    async def match():
        return await sharing.match_room(diary, "a", "p", now=now, book=await diary.read(), limit=2)
    assert await match() is None
    assert not (await diary.read()).reviews
    lines.extend([sharing.Line(i, str(i), msg, datetime.now(), False, False) for i, msg in enumerate(
        ["刚看了动物迁徙的纪录片", "候鸟迁徙的路线跟其他动物迁徙一样吗"], 4)])
    matched = await match()
    assert matched
    assert not await sharing.consider(matched, AsyncMock(return_value={"action": "open", "evidence": [1, 2]}))
    assert (await diary.read()).reviews[-1].action == "pass"


async def test_an_old_reply_to_the_bot_is_not_a_blank_cheque_for_a_different_hobby(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import sharing
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note, Diary

    now = int(time.time())
    diary = Diary(tmp_path, "reader")
    note = Note(at=now, url="https://example.org", title="陶瓷釉色的新模式", interest="陶瓷烧制",
                detail="釉色随温度变化", reaction="真有趣", share=True)
    await diary.edit(lambda book: book.notes.append(note))
    then = datetime.now() - timedelta(hours=6)
    lines = [sharing.Line(i, str(i), msg, then, True, False)
             for i, msg in enumerate(["你上回说怎么改夜间模式", "那个版本已经删了"], 1)]
    monkeypatch.setattr(sharing, "_room", AsyncMock(return_value=(lines, 2)))
    monkeypatch.setattr(sharing, "recent_feedback", AsyncMock(return_value=[]))

    async def match():
        return await sharing.match_room(diary, "a", "p", now=now, book=await diary.read(), limit=2)

    assert await match() is None
    lines.append(sharing.Line(3, "guest", "这个窑的温度会影响颜色吗", then, True, False,
                              reply_context="上次的陶瓷烧制用的是柴窑"))
    candidate = await match()
    assert candidate
    assert await sharing.consider(candidate, AsyncMock(return_value={"action": "open", "evidence": [3]}))


async def test_a_recent_direct_reply_cannot_alone_support_an_unrelated_opening(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import sharing
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note, Diary

    now = int(time.time())
    diary = Diary(tmp_path, "reader")
    note = Note(at=now, url="https://example.org", title="珊瑚礁", interest="海洋生态",
                detail="礁石的生长", reaction="真有趣", share=True)
    await diary.edit(lambda book: book.notes.append(note))
    lines = [sharing.Line(1, "guest", "这个鼠标咋样", datetime.now(), True, False)]
    monkeypatch.setattr(sharing, "_room", AsyncMock(return_value=(lines, 1)))
    monkeypatch.setattr(sharing, "recent_feedback", AsyncMock(return_value=[]))
    match = await sharing.match_room(diary, "a", "p", now=now, book=await diary.read(), limit=2)
    assert match
    assert not await sharing.consider(match, AsyncMock(return_value={"action": "open", "evidence": [1]}))


async def test_new_interests_take_priority_and_a_real_follow_up_survives_restart(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    now = 20000 * 86400
    diary = Diary(tmp_path, "a")
    await saved(diary, now)
    url = "https://camera.example/1"
    choose = AsyncMock(
        side_effect=[
            {"action": "search", "queries": [LINKED]},
            {"action": "read", "item": 1},
            {**REST, "next_idea": "下次看看曝光时长的差别"},
        ]
    )
    search = AsyncMock(return_value=[{"url": url, "title": "夜空的亮点"}])
    fetch = AsyncMock(return_value=Download("<title>相机</title>光线捕捉过程".encode(), url, "page", "text/html"))
    await explore(diary, now=now, choose=choose, search=search, fetch=fetch, room_allowed=lambda _: True)
    await saved(diary, now + 60, group="other", subject="版画", aspect="套色")
    book = await Diary(tmp_path, "a").read()
    new_topic = book.next_interest(now + 3600, lambda _: True)
    assert new_topic is not None
    assert new_topic.subject == "版画"
    book.sessions = 3
    continued = book.next_interest(now + 3600, lambda _: True)
    assert continued is not None
    assert continued.follow_up == "下次看看曝光时长的差别"


async def test_guided_round_does_not_consume_unrelated_inbox_or_bypass_controls(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    now = int(time.time())
    diary = Diary(tmp_path, "a")
    source = {"source": "unused", "received": now, "url": "https://example.org/", "title": "机械打字机"}
    await diary.edit(lambda b: b.inbox.append(source))
    await saved(diary, now)
    choose = AsyncMock(side_effect=[{"action": "read", "item": 1}, REST])
    fetch = AsyncMock()
    await explore(diary, now=now, choose=choose, search=AsyncMock(), fetch=fetch, room_allowed=lambda _: True)
    assert (await diary.read()).inbox == [source]
    assert (await diary.read()).history[0].action == "rejected"
    fetch.assert_not_awaited()
    assert not await explore(diary, now=now, choose=choose, search=AsyncMock(), fetch=fetch, room_allowed=lambda _: True)
    assert (await diary.read()).interests[0].attempts == 1


async def test_real_replies_can_use_different_words(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import sharing
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note, Diary

    now = int(time.time())
    diary = Diary(tmp_path, "reader")
    note = Note(at=now, url="https://example.org", title="双色分层", interest="绘本印刷",
                detail="叠出紫色的影子", reaction="真有趣", share=True)
    await diary.edit(lambda book: book.notes.append(note))
    lines = [sharing.Line(7, "a", "绘本印刷这种效果怎么弄", datetime.now(), False, False),
             sharing.Line(8, "b", "我也想学，哪里有教程", datetime.now(), False, False, reply_row=7)]
    monkeypatch.setattr(sharing, "_room", AsyncMock(return_value=(lines, 8)))
    monkeypatch.setattr(sharing, "recent_feedback", AsyncMock(return_value=[]))
    match = await sharing.match_room(diary, "a", "p", now=now, book=await diary.read(), limit=2)
    assert match
    assert await sharing.consider(match, AsyncMock(return_value={"action": "open", "evidence": [1, 2]}))


def test_follow_up_can_name_the_facet_if_the_live_reply_resolves_the_subject():
    from nonebot_plugin_ai_groupmate.agent.exploration_topics import grounded

    assert grounded(TOPIC, "那星轨曝光呢", "天文摄影要看环境光", [], "天文摄影的镜头怎么选")
    assert not grounded(TOPIC, "那星轨曝光呢", "好啊", [], "天文摄影的镜头怎么选")
    assert not grounded(TOPIC, "那你呢", "天文摄影的星轨曝光", [], "天文摄影的镜头怎么选")


def test_first_query_needs_the_subject_not_just_a_shared_facet():
    from nonebot_plugin_ai_groupmate.agent.curiosity import Journal, StartingPoint

    point = StartingPoint("拼贴美术", "风格")
    book = Journal()
    assert not book.pick(["电子乐 风格"], [], 0, [point])
    assert book.pick(["拼贴美术 版画"], [], 0, [point])
    assert not book.pick(["天气预报"], ["拼贴美术"], 0)


@pytest.mark.parametrize(
    "text",
    [
        "天文摄影 星轨曝光，密码是 secretABC",
        "/查 天文摄影 星轨曝光",
        "天文摄影 星轨曝光 https://example.org/",
        "天文摄影 星轨曝光 @某人",
        "天文摄影 星轨曝光 13512345678",
        "",
    ],
)
def test_private_or_command_like_turns_are_not_interests(text):
    from nonebot_plugin_ai_groupmate.agent.exploration_topics import grounded

    assert not grounded(TOPIC, text, "天文摄影的曝光确实很有意思", [])


async def test_an_empty_search_is_not_an_excuse_to_return_to_an_unrelated_favourite(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, explore

    await saved(Diary(tmp_path, "a"), int(time.time()))
    search = AsyncMock(return_value=[])
    choose = AsyncMock(side_effect=[
        {"action": "search", "queries": [LINKED]},
        {"action": "search", "queries": [OTHER]},
        {"action": "search", "queries": ["堆栈 星轨曝光 天文摄影", "天文摄影 单次长曝光"]}, REST,
    ])
    await explore(Diary(tmp_path, "a"), now=int(time.time()), choose=choose, search=search, fetch=AsyncMock(), room_allowed=lambda _: True)
    assert [c.args[0] for c in search.await_args_list] == [LINKED, "天文摄影 单次长曝光"]
