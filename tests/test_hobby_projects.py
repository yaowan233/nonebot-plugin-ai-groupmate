"""Exercise real private note, queue, review and receipt interfaces with isolated stores."""

from uuid import uuid4
from datetime import timedelta

import pytest
from sqlalchemy import update


@pytest.fixture
def scope(monkeypatch):
    from nonebot_plugin_ai_groupmate import plugin_config

    monkeypatch.setattr(plugin_config, "initiative_enabled", True)
    monkeypatch.setattr(plugin_config, "initiative_discovery_enabled", True)
    monkeypatch.setattr(plugin_config, "proactive_observation_enabled", True)
    return uuid4().hex, uuid4().hex


async def prepare(key: tuple[str, str], focus=""):
    from nonebot_plugin_ai_groupmate.agent.initiative import prepare_initiative

    return await prepare_initiative(*key, [], request_id=None, bot_name="光", discovery=True, platform="demo", focus=focus)


async def note(key, title, thought, **fields):
    meta, _ = await prepare(key, title)
    await meta.on_complete({"kind": "view", "title": title, "thought": thought, **fields})


async def saved(key, title):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import Initiative

    async with get_session() as db:
        return await db.get(Initiative, (*key, title))


async def earlier(key, title):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import Initiative
    from nonebot_plugin_ai_groupmate.scheduled_tasks import utcnow

    async with get_session() as db:
        await db.execute(update(Initiative).where(
            Initiative.bot_id == key[0], Initiative.session_id == key[1], Initiative.title == title,
        ).values(updated_at=utcnow() - timedelta(days=2)))
        await db.commit()


async def seed(key):
    await note(key, "初稿", "先试着让两个部分互换")
    await earlier(key, "初稿")
    await note(key, "第二稿", "隔一阵又想试试逆序")


async def test_repeat_can_be_recognised_without_importing_another_rooms_material(scope, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import initiative
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, due_wakes, claim_wake, prune_initiatives

    bot, group = scope
    monkeypatch.setattr(initiative, "get_bots", lambda: {bot: object()})
    elsewhere = (bot, uuid4().hex)
    await note(elsewhere, "不能跨群的题目", "某个人的小秘密", theme="交换视角")
    await earlier(elsewhere, "不能跨群的题目")
    await note(scope, "步子", "这次从反面开始", theme="交换视角")
    _, local = await prepare(scope)
    assert "反复线索" in local
    assert "某个人的小秘密" not in local
    assert "不能跨群的题目" not in local
    assert elsewhere[1] not in local
    sibling = (uuid4().hex, group)
    await note(sibling, "步子", "不同账号", theme="交换视角")
    assert "反复线索" not in (await prepare(sibling))[1]
    await prune_initiatives()
    due = [w for w in await due_wakes([bot], utcnow()) if w.key == scope]
    assert len(due) == 1
    assert due[0].discovery
    assert await claim_wake(due[0], utcnow())
    assert not await claim_wake(due[0], utcnow())
    await prune_initiatives()
    assert not any(w.key == scope for w in await due_wakes([bot], utcnow()))
    await note(scope, "另一面", "排出前后两段", basis=["步子"], goal="交换视角后还认得出来吗",
               work="甲在门内，乙在门外。互换后，门消失了。", next_step="试试去掉角色名字")
    item = await saved(scope, "另一面")
    assert item
    assert item.project


async def test_hobbies_need_repeated_evidence_and_make_bounded_durable_revisions(scope):
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, due_wakes, claim_wake

    await note(scope, "初稿", "想试一下")
    proposal = {"goal": "探索顺序", "work": "先是风，后是雨。", "next_step": "换一次顺序"}
    for basis in (["初稿"], ["初稿", "初稿"], ["初稿", "不存在"]):
        await note(scope, "回环", "真的动手了", basis=basis, **proposal)
        assert not await saved(scope, "回环")
    await seed(scope)
    await note(scope, "回环", "第一版", basis=["初稿", "第二稿"], **proposal)
    item = await saved(scope, "回环")
    assert item
    assert item.project
    assert item.kind == "wish"
    assert item.project["goal"] == "探索顺序"
    assert item.expires_at > utcnow() + timedelta(days=30)
    due = next(w for w in await due_wakes([scope[0]], utcnow() + timedelta(hours=12)) if w.title == "回环")
    assert due.discovery
    assert await claim_wake(due, utcnow() + timedelta(hours=12))
    assert "先是风，后是雨。" in (await prepare(scope, "回环"))[1]
    assert "先是风，后是雨。" not in (await prepare((scope[0], uuid4().hex)))[1]
    for i in range(6):
        await note(scope, "回环", f"改到{i}", work=f"第{i}次变奏，雨后起风。", next_step="再删一行")
    final = await saved(scope, "回环")
    assert final
    assert final.project
    editions = final.project["editions"]
    assert len(editions) == 4
    assert editions[0]["body"] == proposal["work"]
    assert editions[-1]["number"] == 7
    assert "第5次变奏" in editions[-1]["body"]
    await note(scope, "回环", "改名重复", work=editions[-1]["body"], next_step="再删一行")
    after = await saved(scope, "回环")
    assert after
    assert after.revision == final.revision


async def test_a_personal_reaction_is_not_an_offer_to_publish_the_work(scope):
    from nonebot_plugin_ai_groupmate.agent.feedback import record_post
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, claim_share, pending_shares

    await seed(scope)
    fields = {"goal": "做一组不同的声响", "basis": ["初稿", "第二稿"], "next_step": "再试一种材质"}
    await note(scope, "听感", "试了两种材质", work="不公开的第一稿", **fields)
    assert not await pending_shares([scope], utcnow())
    await note(scope, "听感", "意外喜欢旧版", work="不公开的第二稿", next_step="换一种速度",
               moment={"change": "换了材质反而更钝了", "reaction": "有点舍不得第一版"})
    now = utcnow()
    wake, = await pending_shares([scope], now)
    assert "换了材质" in wake.proposal
    assert "舍不得" in wake.proposal
    assert "不公开" not in wake.proposal
    assert "换一种速度" not in wake.proposal
    assert await claim_share(wake, now)
    await record_post(scope, "demo", "1807", "不公开的第二稿", title="听感", opening=True, now=now, revision=wake.revision)
    item = await saved(scope, "听感")
    assert item is not None
    assert item.project
    assert len(item.project["editions"]) == 2
    assert "receipt" not in item.project
    assert "offered" not in item.project
    assert item.next_step == "换一种速度"
    await note(scope, "听感", "想换个听众", invite="猜猜哪版更短")
    offer, = await pending_shares([scope], utcnow())
    assert "不公开的第二稿" in offer.proposal


async def test_wanting_to_show_something_is_separate_from_inviting_people_or_sharing_private_notes(scope, monkeypatch):
    from unittest.mock import AsyncMock

    from nonebot_plugin_ai_groupmate.agent import sound
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, claim_share, pending_shares

    queue = AsyncMock(return_value=("pending", b""))
    monkeypatch.setattr(sound, "available", lambda: True)
    monkeypatch.setattr(sound, "exchange", queue)
    await seed(scope)
    await note(scope, "风铃", "两个音碰在一起", basis=["初稿", "第二稿"], goal="找不同的音色",
               work="不能公开的旧稿", next_step="想换一个结尾")
    await note(scope, "风铃", "这一版有点像风吹过", show="最喜欢末尾两声叠在一起的地方",
               work='{"kind":"effect","description":"细小风铃彼此碰撞后渐渐消散","seconds":4}', work_format="sound", next_step="还想做一整首")
    assert queue.await_count == 1
    assert queue.await_args
    assert queue.await_args.args[1].kind == "effect"
    assert not await pending_shares([scope], utcnow())
    queue.return_value = "ready", b"verified-sound-fixture"
    item, = await pending_shares([scope], utcnow())
    assert all(call.args[1] is None for call in queue.await_args_list[1:])
    assert "最喜欢末尾两声" in item.proposal
    assert "同意展示成品" in item.proposal
    assert all(s not in item.proposal for s in ("不能公开", "想邀请大家", "还想做一整首", "细小风铃"))
    await note(scope, "风铃", "这次先放着", withdraw=True, next_step="再等等")
    assert not await pending_shares([scope], utcnow())
    assert not await claim_share(item, utcnow())


@pytest.mark.parametrize(("fmt", "work"), [
    ("sound", "[]"),
    ("sound", '{"kind":"effect","seconds":-1}'),
    ("svg", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 3 3"><use href="file:///external"/></svg>'),
    ("svg", '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 3 3"><use id="loop" href="#loop"/></svg>'),
    ("svg", '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 2"/></svg>'),
    ("html", '<a href="https://example.org">外部页面</a>'),
    ("html", "<html><head><script>void 0</script></head><body>不可执行</body></html>"),
    ("html", '<details onclick="void 0">内容</details>'),
])
async def test_unsafe_or_unrenderable_work_never_queues_an_exhibit(scope, fmt, work):
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, pending_shares

    await seed(scope)
    await note(scope, "展览", "这一版的尝试", basis=["初稿", "第二稿"], goal="尝试新材料",
               work=work, work_format=fmt, show="看看最新的效果")
    assert not await pending_shares([scope], utcnow())


async def test_only_a_claimed_current_edition_with_a_receipt_reaches_the_workspace(scope, tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import agent, plugin_config
    from nonebot_plugin_ai_groupmate.agent.feedback import record_post
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, due_wakes, claim_wake, claim_share, stop_wishes, pending_shares
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileWorkspace

    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(plugin_config, "agent_file_tools_enabled", True)
    files = FileWorkspace(tmp_path / "agent_files", session_id=scope[1], user_id="participant", bot_id=scope[0], is_private=False)
    await seed(scope)
    fields = {"goal": "两次想法做成一件东西", "basis": ["初稿", "第二稿"], "invite": "自由改一处", "next_step": "再作一次变换"}
    await note(scope, "变换", "不应展示", work="⟦受保护的任务引用⟧", **fields)
    await note(scope, "变换", "还没写成", **fields)
    assert not await saved(scope, "变换")
    await note(scope, "变换", "旧稿", work="向前推动一步", **fields)
    stale, = await pending_shares([scope], utcnow())
    await note(scope, "变换", "新版", work="向后退两步", invite="自由改一处", next_step="待续", share_after_minutes=20)
    assert not await claim_share(stale, utcnow())
    assert not await pending_shares([scope], utcnow())
    now = utcnow() + timedelta(minutes=21)
    fresh, = await pending_shares([scope], now)

    async def confirm(revision, message_id):
        await record_post(scope, "demo", message_id, "向后退两步，想请大家改一处", title="变换", opening=True, now=now, revision=revision)

    await confirm(fresh.revision, "291")
    assert await claim_share(fresh, now)
    assert not await claim_share(fresh, now)
    await confirm(stale.revision, "292")
    await confirm(fresh.revision, "")
    await record_post(scope, "demo", "301", "临时换了个话题", title="变换", opening=True, now=now, revision=fresh.revision)
    assert not files.list()
    await confirm(fresh.revision, "293")
    await confirm(fresh.revision, "293")
    await confirm(fresh.revision, "294")
    published, = files.list()
    assert files.read(published.file_id).decode() == "向后退两步"
    row = await saved(scope, "变换")
    assert row
    assert row.project
    assert row.project["receipt"]["message_id"] == "293"
    assert row.wake_at
    assert row.feedback_at
    assert row.wake_at > row.feedback_at
    review, = await due_wakes([scope[0]], row.feedback_at)
    assert review.reason == "feedback"
    assert await claim_wake(review, row.feedback_at)
    assert not await claim_wake(review, row.feedback_at)
    future, = await due_wakes([scope[0]], row.wake_at)
    assert future.reason == "explore_time"
    await note(scope, "变换", "想重复发", invite="有谁再改一下")
    assert not await pending_shares([scope], utcnow())
    await stop_wishes(scope)
    assert not await claim_wake(future, row.wake_at)
    assert not await saved(scope, "变换")
    assert len(files.list()) == 1


async def test_full_shared_storage_keeps_private_work_and_does_not_evict_another_member(scope, tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import agent, plugin_config
    from nonebot_plugin_ai_groupmate.agent.feedback import record_post
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, claim_share, pending_shares
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileWorkspace

    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(plugin_config, "agent_workspace_group_files", 1)
    monkeypatch.setattr(plugin_config, "agent_file_tools_enabled", True)
    files = FileWorkspace(tmp_path / "agent_files", session_id=scope[1], user_id="peer", bot_id=scope[0], is_private=False)
    other = files.save(b"preserve me", "existing.md")
    await seed(scope)
    await note(scope, "留白", "想试试一起写", goal="压成两行", basis=["第二稿", "初稿"], work="起点\n终点", invite="中间加点什么")
    offer, = await pending_shares([scope], utcnow())
    assert await claim_share(offer, utcnow())
    await record_post(scope, "demo", "345", "起点 终点，中间加点什么", title=offer.title, opening=True, now=utcnow(), revision=offer.revision)
    item = await saved(scope, "留白")
    assert item
    assert item.project
    assert item.feedback_at
    assert "file_id" not in item.project["receipt"]
    assert item.project["editions"][-1]["body"] == "起点\n终点"
    assert not await pending_shares([scope], utcnow())
    assert len(files.list()) == 1
    assert files.read(other.file_id) == b"preserve me"


async def test_time_separated_views_need_not_share_a_keyword_to_be_considered_together(scope, monkeypatch):
    from nonebot_plugin_ai_groupmate import plugin_config
    from nonebot_plugin_ai_groupmate.agent import initiative

    monkeypatch.setattr(initiative, "get_bots", lambda: {scope[0]: object()})
    await seed(scope)
    assert "反复线索" not in (await prepare(scope))[1]
    monkeypatch.setattr(plugin_config, "initiative_discovery_enabled", False)
    await initiative.prune_initiatives()
    assert not await initiative.due_wakes([scope[0]], initiative.utcnow())
    monkeypatch.setattr(plugin_config, "initiative_discovery_enabled", True)
    await initiative.prune_initiatives()
    await initiative.prune_initiatives()
    review, = await initiative.due_wakes([scope[0]], initiative.utcnow())
    assert review.title == "第二稿"
    assert review.reason == "reflect"
    assert await initiative.claim_wake(review, initiative.utcnow())
    await note(scope, "第二稿", "看来是巧合，不继续")
    await initiative.prune_initiatives()
    assert not await initiative.due_wakes([scope[0]], initiative.utcnow())


async def test_same_note_must_have_distinct_attempts_over_time_and_cannot_be_overwritten_by_a_chat(scope):
    from nonebot_plugin_ai_groupmate.agent.initiative import prepare_initiative

    await note(scope, "映射", "先改顺序", kind="wish", next_step="打乱")
    await note(scope, "映射", "又换了一次", kind="wish", next_step="还原")
    assert "反复线索" not in (await prepare(scope))[1]
    group = scope[0], uuid4().hex
    await note(group, "曲线", "先画一个圆")
    await earlier(group, "曲线")
    await note(group, "曲线", "第二次把圆拆开")
    assert "反复线索" in (await prepare(group))[1]
    await note(group, "曲线", "有了新的办法", basis=["曲线"], goal="慢慢做成一组变换", work="开始 → 结束")
    meta, prompt = await prepare_initiative(group[0], group[1], [], request_id=None, bot_name="光", speaker="member")
    assert "开始 → 结束" not in prompt
    await meta.on_complete({"kind": "drop", "title": "曲线"})
    assert await saved(group, "曲线")
    await note(group, "曲线", "", kind="drop")
    assert not await saved(group, "曲线")


async def test_structured_work_must_be_valid_and_can_be_edited_in_its_original_format(scope, monkeypatch, tmp_path):
    import json

    from nonebot_plugin_ai_groupmate import agent, plugin_config
    from nonebot_plugin_ai_groupmate.agent.feedback import record_post
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, claim_share, pending_shares
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileWorkspace

    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(plugin_config, "agent_file_tools_enabled", True)
    await seed(scope)
    fields = {"basis": ["初稿", "第二稿"], "goal": "变换的步骤"}
    await note(scope, "转换", "填了一半", **fields, work='{"x":', work_format="json")
    await note(scope, "转换", "不能指定路径", **fields, work="一行", work_format="../../secret")
    assert not await saved(scope, "转换")
    await note(scope, "转换", "第一次", **fields, work='{"x": 2}', work_format="json")
    await note(scope, "转换", "再走一步", work='{"x": 3}', invite="试试其他方向")
    offer, = await pending_shares([scope], utcnow())
    assert await claim_share(offer, utcnow())
    await record_post(scope, "demo", "678", '{"x": 3} 试试其他方向', title=offer.title, opening=True, now=utcnow(), revision=offer.revision)
    files = FileWorkspace(tmp_path / "agent_files", session_id=scope[1], user_id="peer", bot_id=scope[0], is_private=False)
    published, = files.list()
    assert published.name == "转换 v2.json"
    assert json.loads(files.read(published.file_id)) == {"x": 3}
    assert not files.can_delete(published.owner_key)


async def test_only_new_work_renews_a_project_after_it_stalls(scope):
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, due_wakes

    await seed(scope)
    await note(scope, "复试", "还想试试", basis=["初稿", "第二稿"], goal="验证第一步", next_step="先选一个标记")
    first = await saved(scope, "复试")
    assert first
    await note(scope, "复试", "改一改计划", next_step="缩小范围")
    await note(scope, "复试", "再改一改计划", next_step="再缩小范围", after_minutes=20)
    paused = await saved(scope, "复试")
    assert paused
    assert paused.expires_at == first.expires_at
    assert not await due_wakes([scope[0]], utcnow() + timedelta(days=1))
    await note(scope, "复试", "亲手试了", work="## 对照\n\n左三，右二。", work_format="md", next_step="换一下顺序")
    active = await saved(scope, "复试")
    assert active
    assert active.expires_at > first.expires_at
    assert active.wake_at
    assert active.wake_reason == "explore_time"


async def test_a_piece_can_be_shared_without_making_the_rest_public(scope):
    from nonebot_plugin_ai_groupmate.agent.feedback import record_post
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, claim_share, pending_shares

    await seed(scope)
    await note(scope, "倒影", "有点喜欢这个反差", goal="试试不同的开头", basis=["初稿", "第二稿"],
               work="没想好怎么写的前半段\n水面比天空先亮。\n只想留给自己的结尾")
    for invalid in ({"excerpt": "并不存在的一句"}, {"excerpt": "先亮", "invite": "改一句"}):
        await note(scope, "倒影", "想给人看", **invalid)
        assert not await pending_shares([scope], utcnow())
    await note(scope, "倒影", "我最喜欢中间那句", excerpt="水面比天空先亮。")
    now = utcnow()
    share, = await pending_shares([scope], now)
    assert "水面比天空先亮。" in share.proposal
    assert not any(s in share.proposal for s in ("前半段", "结尾", "想邀请大家"))
    assert await claim_share(share, now)
    await record_post(scope, "demo", "1087", "水面比天空先亮。", title=share.title, opening=True,
                      now=now, revision=share.revision)
    item = await saved(scope, share.title)
    assert item
    assert item.project
    assert "receipt" not in item.project
    await note(scope, share.title, "重写了", work="雨点先落下来。", excerpt="水面比天空先亮。")
    assert not await pending_shares([scope], utcnow())


async def test_revisit_a_favourite_privately_once_per_edition_before_starting_more(scope):
    from nonebot_plugin_ai_groupmate.agent.hobbies import queue_reviews
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, due_wakes, claim_wake, pending_shares

    bot, _ = scope
    other = bot, uuid4().hex
    for key in [scope, other]:
        await seed(key)
        await note(key, "节奏", "先拼一轮", goal="换几种节拍", basis=["初稿", "第二稿"], work="短长短长")
    await note(scope, "节奏", "改了重音", work="短短长长")
    before = await saved(scope, "节奏")
    assert before
    later = utcnow() + timedelta(hours=7)
    await queue_reviews(later, [bot])
    await queue_reviews(later, [bot])
    wake, = await due_wakes([bot], later)
    assert wake.key == scope
    assert wake.reason == "resume"
    assert wake.discovery
    assert await claim_wake(wake, later)
    assert not await claim_wake(wake, later)
    assert not await pending_shares([scope, other], later)
    await queue_reviews(later + timedelta(hours=1), [bot])
    assert not await due_wakes([bot], later + timedelta(hours=1))
    again = later + timedelta(hours=8)
    await queue_reviews(again, [bot])
    next_one, = await due_wakes([bot], again)
    assert next_one.key == other
    assert await claim_wake(next_one, again)
    await queue_reviews(again + timedelta(days=1), [bot])
    assert not any(w.reason == "resume" for w in await due_wakes([bot], again + timedelta(days=1)))
    after = await saved(scope, "节奏")
    assert after
    assert after.expires_at == before.expires_at


async def test_private_revisit_learns_from_real_responses_and_skips_resting_projects(scope):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import InitiativePost
    from nonebot_plugin_ai_groupmate.agent.hobbies import queue_reviews
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, due_wakes

    bot, _ = scope
    await seed(scope)
    for title in ("风", "光", "声"):
        await note(scope, title, "记录今天的变化", goal="观察一周", basis=["初稿", "第二稿"], work=f"{title}从东边来")
    await note(scope, "风", "先放一放", rest=True)
    await note(scope, "声", "换了一个位置", work="东边的声音变远了")
    now = utcnow()
    async with get_session() as db:
        for title, reaction in [("风", "continued"), ("光", "continued"), ("声", "unwelcome")]:
            db.add(InitiativePost(platform="demo", bot_id=bot, session_id=scope[1], title=title,
                                  message_id=uuid4().hex, excerpt="今天的发现", opening=True,
                                  reaction=reaction, created_at=now, continued_by="826" if reaction == "continued" else None))
        await db.commit()
    later = now + timedelta(hours=7)
    await queue_reviews(later, [bot])
    wake, = await due_wakes([bot], later)
    assert wake.reason == "resume"
    assert wake.title == "光"


async def test_showing_an_edition_without_an_answer_does_not_kill_private_interest(scope):
    from nonebot_plugin_ai_groupmate.agent.hobbies import queue_reviews
    from nonebot_plugin_ai_groupmate.agent.feedback import record_post
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, due_wakes, claim_wake, claim_share, pending_shares

    await seed(scope)
    await note(scope, "风的地图", "这格好像在转", goal="找找会动的图形", basis=["初稿", "第二稿"],
               work="↖↗↘↙", excerpt="↖↗↘↙")
    now = utcnow()
    offered, = await pending_shares([scope], now)
    assert await claim_share(offered, now)
    await record_post(scope, "demo", "8642", "↖↗↘↙", title=offered.title, opening=True, now=now, revision=offered.revision)
    later = now + timedelta(days=1)
    await queue_reviews(later, [scope[0]])
    wake, = await due_wakes([scope[0]], later)
    assert wake.reason == "resume"
    assert wake.title == "风的地图"
    assert await claim_wake(wake, later)
    assert not await pending_shares([scope], later)


async def test_favourite_can_return_while_still_waiting_to_share_then_once_after_a_week(scope, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import hobbies, initiative

    await seed(scope)
    start = initiative.utcnow()
    monkeypatch.setattr(initiative, "utcnow", lambda: start)
    await note(scope, "逆序", "两头都能读", goal="从两头写东西", basis=["初稿", "第二稿"],
               work="从左到右", drive="我喜欢前后交换之后意思忽然变掉")
    now = start + timedelta(days=2)
    monkeypatch.setattr(initiative, "utcnow", lambda: now)
    await note(scope, "逆序", "再试一种变化", work="从右到左", excerpt="从右到左")
    assert "我喜欢前后交换" in (await prepare(scope))[1]
    later = now + timedelta(hours=7)
    bot = scope[0]
    await hobbies.queue_reviews(later, [bot])
    wake, = await initiative.due_wakes([bot], later)
    assert wake.reason == "resume"
    assert await initiative.claim_wake(wake, later)
    assert await initiative.pending_shares([scope], now + timedelta(days=6))
    assert not await initiative.pending_shares([scope], now + timedelta(days=7))
    for days, count in ((1, 0), (8, 1), (17, 0)):
        at = later + timedelta(days=days)
        await hobbies.queue_reviews(at, [bot])
        ready = await initiative.due_wakes([bot], at)
        assert sum(w.reason == "resume" for w in ready) == count
        for due in ready:
            assert await initiative.claim_wake(due, at)


async def test_private_updates_do_not_replace_a_waiting_excerpt_or_extend_its_deadline(scope, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import initiative

    await seed(scope)
    await note(scope, "逆序", "初版出来了", goal="从两头写东西", basis=["初稿", "第二稿"],
               work="没打算晒的开头\n末尾", excerpt="末尾")
    now = initiative.utcnow()
    first, = await initiative.pending_shares([scope], now)
    assert await initiative.claim_share(first, now, wait_minutes=60, latest="123", platform="demo", evidence=("1", "2"))
    monkeypatch.setattr(initiative, "utcnow", lambda: now + timedelta(minutes=30))
    await note(scope, "逆序", "留给自己的想法", next_step="下一版加一句")
    assert not await initiative.pending_shares([scope], now + timedelta(minutes=45))
    waiting, = await initiative.pending_shares([scope], now + timedelta(hours=2))
    assert waiting.proposal == first.proposal
    assert "没打算晒" not in waiting.proposal
    assert waiting.support == ("1", "2")
    assert not await initiative.pending_shares([scope], now + timedelta(days=7))
    await note(scope, "逆序", "没那么想说了", withdraw=True)
    assert not await initiative.pending_shares([scope], now + timedelta(hours=2))


async def test_full_notebook_keeps_waiting_idea_but_stops_after_three_misses(scope, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import initiative

    now = initiative.utcnow()
    await note(scope, "想分享的事", "做了一半", share="有个意外的发现")
    for i in range(6):
        monkeypatch.setattr(initiative, "utcnow", lambda i=i: now + timedelta(minutes=1 + i))
        await note(scope, f"随手记{i}", "路过")
    assert not await saved(scope, "随手记0")
    for attempt in range(3):
        at = now + timedelta(hours=1 + attempt * 4)
        wake, = await initiative.pending_shares([scope], at)
        assert wake.attempts == attempt
        assert await initiative.claim_share(wake, at, wait_minutes=30, latest=str(100 + attempt))
        assert not await initiative.claim_share(wake, at + timedelta(hours=4))
    assert not await initiative.pending_shares([scope], now + timedelta(hours=18))
    retained = await saved(scope, "想分享的事")
    assert retained is not None
    assert retained.thought == "做了一半"


async def test_new_projects_across_rooms_slow_idle_starts_without_leaking_material(scope):
    from nonebot_plugin_ai_groupmate.agent import hobbies, initiative

    bot = scope[0]
    for i in range(3):
        key = (bot, uuid4().hex)
        await seed(key)
        await note(key, f"别处的私稿{i}", "试好了", goal="试试换个顺序", basis=["初稿", "第二稿"], work=f"底稿{i}")
    await seed(scope)
    _, prompt = await prepare(scope)
    assert "先做自己还惦记的旧作" in prompt
    assert "别处的私稿" not in prompt
    now = initiative.utcnow()
    await hobbies.queue_reviews(now, [bot])
    assert not await initiative.due_wakes([bot], now)
    await hobbies.queue_reviews(now + timedelta(hours=8), [bot])
    wake, = await initiative.due_wakes([bot], now + timedelta(hours=8))
    assert wake.reason == "resume"
