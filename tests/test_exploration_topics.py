"""The room supplies the starting question, never private text for a web query."""
import time
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

TOPIC = {"subject": "天文摄影", "aspect": "星轨曝光", "evidence": [1, 2]}
OTHER = "机械打字机 收藏"
LINKED = "天文摄影 星轨曝光 堆栈"
REST = {"action": "rest", "minutes": 30}


async def populate(owner, now, rows):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import StructuredMessage

    async with get_session() as db:
        for n, (room, sender, text, age) in enumerate(rows):
            db.add(StructuredMessage(
                platform="OneBot V11", scope="group", session_id=room, bot_id=owner, sender_kind="user",
                platform_id=f"{owner}-{n}", sender_id=sender, sender_name="不应泄露的昵称", reply_to_id=None,
                parts=[{"type": "text", "text": text}], created_at=datetime.fromtimestamp(now) - timedelta(seconds=age),
            ))
        await db.commit()


def discussion():
    return [
        ("room-hobby", "first", "天文摄影拍星轨怎么控制曝光，我家阳台太亮了", 3600),
        ("room-hobby", "second", "天文摄影的星轨我也在试，单张曝光别太久", 3580),
    ]


async def test_real_browse_starts_from_one_conversation_then_can_branch(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import roaming
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note, Diary
    from nonebot_plugin_ai_groupmate.agent.web_fetch import Download

    now = int(time.time())
    owner = "reader-primary"
    diary = Diary(tmp_path, owner)
    await populate(owner, now, discussion() + [
        ("room-off", "first", "关闭的群聊在讨论封面设计", 50),
        ("room-off", "second", "封面设计的字体排版我也想聊", 40),
        ("room-hobby", "third", "密码是 secretABC", 3570),
        ("room-hobby", owner, "这条是自己的话", 3560),
    ] + [("flood", "one", f"一个人的噪声 {i}", i) for i in range(160)])
    await populate("reader-other", now, [("room-hobby", "third", "另一个账号的文字", 3550)])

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
    assert await roaming.browse(diary, ScopedConfig(), now=now, allowed=lambda: True, room_allowed=lambda r: r != "room-off")
    assert [c.args[0] for c in search.await_args_list] == [LINKED, "传感器的热噪声"]
    assert "热噪声" in decisions.await_args_list[3].args[0]["page"]["text"]
    assert not decisions.await_args_list[3].args[0]["starting_points"]
    planner.assert_awaited_once()
    assert "阳台" in str(planner.await_args)
    assert not any(word in str(planner.await_args) for word in ("secretABC", "另一个账号", "关闭的群", "自己的话", "噪声", "昵称"))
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
    {"evidence": [1, 1]}, {"evidence": [1, 44]}, {"subject": "深海热泉"},
    {"subject": "不应泄露的昵称"}, {"aspect": "星轨@某人"}, {"aspect": "星轨123456789"},
    {"aspect": "星轨怎么控制曝光"}, {"aspect": "天文摄影"},
])
async def test_no_invented_support_identifiers_or_copied_phrases(tmp_path, bad):
    from nonebot_plugin_ai_groupmate.agent.exploration_topics import starting_points

    now = int(time.time())
    owner = f"invalid-{tmp_path.name}"
    await populate(owner, now, discussion())
    choose = AsyncMock(return_value={"topics": [{**TOPIC, **bad}]})
    assert not await starting_points(owner, now, choose, room_allowed=lambda _: True)
    choose.assert_awaited_once()


async def test_cannot_join_senders_across_rooms_or_silences(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.exploration_topics import starting_points

    now = int(time.time())
    owner = "isolated-reader"
    await populate(owner, now, [
        ("a", "first", "想看天文摄影的星轨曝光", 1000),
        ("b", "second", "天文摄影的星轨曝光试了吗", 990),
        ("a", "second", "天文摄影的星轨曝光怎么做", 46*3600),
        ("b", "third", "天文摄影的星轨曝光试了吗", 980),
        ("c", "first", "天文摄影选什么镜头", 52*3600),
        ("c", "other", "天文摄影我喜欢定焦", 52*3600-30),
    ])
    choose = AsyncMock()
    assert not await starting_points(owner, now, choose, room_allowed=lambda _: True)
    choose.assert_not_awaited()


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


async def test_one_free_round_and_guided_rounds_even_after_a_restart(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, StartingPoint, explore

    now = 20000 * 86400
    suggest = AsyncMock(return_value=[StartingPoint("天文摄影", "星轨曝光")])
    search = AsyncMock(return_value=[])
    for i in range(4):
        choose = AsyncMock(side_effect=[{"action": "search", "queries": [OTHER, f"{LINKED} {i}"]}, REST])
        assert await explore(Diary(tmp_path, "a"), now=now+i*3600, choose=choose, search=search, fetch=AsyncMock(),
                             suggest=suggest)
    assert suggest.await_count == 3
    assert [c.args[0] for c in search.await_args_list] == [f"{LINKED} 0", f"{LINKED} 1", f"{LINKED} 2", OTHER]


async def test_guided_round_does_not_consume_unrelated_inbox_or_bypass_controls(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, StartingPoint, explore

    now = int(time.time())
    diary = Diary(tmp_path, "a")
    source = {"source": "unused", "received": now, "url": "https://example.org/", "title": "机械打字机"}
    await diary.edit(lambda b: b.inbox.append(source))
    suggest = AsyncMock(return_value=[StartingPoint("天文摄影", "星轨曝光")])
    choose = AsyncMock(side_effect=[{"action": "read", "item": 1}, REST])
    fetch = AsyncMock()
    await explore(diary, now=now, choose=choose, search=AsyncMock(), fetch=fetch, suggest=suggest)
    assert (await diary.read()).inbox == [source]
    assert (await diary.read()).history[0].action == "rejected"
    fetch.assert_not_awaited()
    assert not await explore(diary, now=now, choose=choose, search=AsyncMock(), fetch=fetch, suggest=suggest)
    suggest.assert_awaited_once()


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


async def test_no_plan_from_repeated_templates_or_single_word_collisions():
    from nonebot_plugin_ai_groupmate.agent.exploration_topics import starting_points

    now = int(time.time())
    await populate("template-reader", now, [
        ("template-room", "first", "这次抽取了特别幸运的奖品 红宝石", 300),
        ("template-room", "second", "这次抽取了特别幸运的奖品 蓝宝石", 270),
        ("template-room", "third", "这次抽取了特别幸运的奖品 白宝石", 260),
        ("room-two", "first", "相机开微距模式好用吗", 220),
        ("room-two", "second", "我今天做了植物标本", 210),
    ])
    choose = AsyncMock(return_value={"topics": [{"subject": "植物", "aspect": "生长模式", "evidence": [1, 2]}]})
    assert not await starting_points("template-reader", now, choose, room_allowed=lambda _: True)
    choose.assert_awaited_once()


def test_first_query_needs_the_subject_not_just_a_shared_facet():
    from nonebot_plugin_ai_groupmate.agent.curiosity import Journal, StartingPoint

    point = StartingPoint("拼贴美术", "风格")
    book = Journal()
    assert not book.pick(["电子乐 风格"], [], 0, [point])
    assert book.pick(["拼贴美术 版画"], [], 0, [point])
    assert not book.pick(["天气预报"], ["拼贴美术"], 0)


async def test_menu_receipts_with_changing_fields_do_not_become_a_joint_hobby():
    from nonebot_plugin_ai_groupmate.agent.exploration_topics import starting_points

    now = int(time.time())
    await populate("menu-reader", now, [
        ("room-menu", "first", "本日签到", 150),
        ("room-menu", "service", "本日签到成功 +34 奖励\n账户上限 58\n交易记录已保存\n常用功能入口", 149),
        ("room-menu", "second", "本日签到状态", 147),
        ("room-menu", "service", "查询本日签到情况 +9\n账户余额 11\n打印凭证与奖励清单\n常用功能入口", 146),
        ("room-menu", "service", "最新一笔入账 6\n请在 24 小时内兑换\n请自行检查余额\n常用功能入口", 145),
    ])
    choose = AsyncMock(return_value={"topics": []})
    await starting_points("menu-reader", now, choose, room_allowed=lambda _: True)
    assert "余额" not in str(choose.await_args_list)
    assert "奖励" not in str(choose.await_args_list)


async def test_an_empty_search_is_not_an_excuse_to_return_to_an_unrelated_favourite(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary, StartingPoint, explore

    suggest = AsyncMock(return_value=[StartingPoint("天文摄影", "星轨曝光")])
    search = AsyncMock(return_value=[])
    choose = AsyncMock(side_effect=[
        {"action": "search", "queries": [LINKED]},
        {"action": "search", "queries": [OTHER]},
        {"action": "search", "queries": ["堆栈 星轨曝光 天文摄影", "天文摄影 单次长曝光"]}, REST,
    ])
    await explore(Diary(tmp_path, "a"), now=int(time.time()), choose=choose, search=search, fetch=AsyncMock(), suggest=suggest)
    assert [c.args[0] for c in search.await_args_list] == [LINKED, "天文摄影 单次长曝光"]
