"""Exercise private making, publication gates and received feedback via agent turns."""

import json
from uuid import uuid4

from test_discovery import heard, discover, explorer as explorer, notebook as notebook
from test_hobby_projects import note, seed, scope as scope, prepare


async def test_author_can_change_medium_for_a_reason_and_keep_the_reason_private(scope):
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, pending_shares

    await seed(scope)
    await note(scope, "曲面", "第一次", goal="想试不同视角", basis=["初稿", "第二稿"], work="一张纸反过来")
    _, context = await prepare(scope, "曲面")
    assert "可选形式" in context
    await note(
        scope,
        "曲面",
        "刚才不够直观",
        work="<details><summary>翻面</summary>另一面</details>",
        form={"medium": "html", "alternative": "txt", "why": "想让人自己揭开这一层"},
        show="可以翻过来",
    )
    _, context = await prepare(scope, "曲面")
    assert "想让人自己揭开这一层" in context
    assert "html" in context
    offers = await pending_shares([scope], utcnow())
    assert len(offers) == 1
    assert all("想让人" not in item.proposal for item in offers)
    _, foreign = await prepare((scope[0], uuid4().hex))
    assert "想让人" not in foreign


async def test_review_of_rendered_work_can_lead_to_a_private_revision(explorer, scope, monkeypatch):
    from datetime import timedelta

    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, due_wakes, pending_shares

    group = scope[1]
    key = ("bot", group)
    await seed(key)
    await heard(group, "背面也有变化")
    explorer.decisions.extend(
        [
            (
                "finish",
                {
                    "initiative": {
                        "kind": "view",
                        "title": "曲面",
                        "thought": "看起来怎么样",
                        "basis": ["初稿", "第二稿"],
                        "goal": "试试空间",
                        "work": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40"><rect width="60" height="40" fill="red"/></svg>',
                        "form": {"medium": "svg", "alternative": "txt", "why": "想看到空白的分量"},
                    }
                },
            ),
            (
                "finish",
                {
                    "impulse": {
                        "review": {"keep": "右边没有画满", "taste": "我喜欢不对称的平衡", "revise": "把右边再空出一点"}
                    }
                },
            ),
        ]
    )
    await discover(group)
    assert "data:image/png;base64," in explorer.inputs[-1]
    assert "想看到空白的分量" in explorer.inputs[-1]
    _, private = await prepare(key, "曲面")
    assert "我喜欢不对称的平衡" in private
    assert "把右边再空出一点" in private
    later = utcnow() + timedelta(hours=12)
    assert any(w.key == key and w.discovery and w.title == "曲面" for w in await due_wakes(["bot"], later))
    assert not await pending_shares([key], later)
    from test_discovery import thoughts

    assert "我喜欢不对称的平衡" not in await thoughts(group)

    from nonebot_plugin_ai_groupmate.agent import discovery, initiative

    (wake,) = [w for w in await due_wakes(["bot"], later) if w.key == key]
    monkeypatch.setattr(initiative, "utcnow", lambda: later)
    monkeypatch.setattr(discovery, "utcnow", lambda: later)
    explorer.decisions.extend(
        [
            (
                "finish",
                {
                    "initiative": {
                        "kind": "view",
                        "title": "曲面",
                        "thought": "把那块空白放大了",
                        "form": {"medium": "svg", "alternative": "html", "why": "比较两边的大小"},
                        "work": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40"><rect width="40" height="40" fill="red"/></svg>',
                    }
                },
            ),
            ("finish", {"impulse": {"review": {"keep": "空白更明显"}, "show": "留了一半出来"}}),
        ]
    )
    await discovery.discover_interests(*key, platform="OneBot V11", request_id=None, wake=wake)
    assert "把右边再空出一点" in explorer.inputs[-2]
    (offer,) = await pending_shares([key], later)
    assert json.loads(offer.proposal)["版本"] == 2
    assert "把右边再空出一点" not in offer.proposal
    _, next_creation = await prepare(key)
    assert "我喜欢不对称的平衡" in next_creation


async def test_pending_audio_is_checked_once_ready_without_spending_the_creators_plan(explorer, scope, monkeypatch):
    from datetime import timedelta
    from unittest.mock import AsyncMock, MagicMock

    from test_hobby_projects import saved

    from nonebot_plugin_ai_groupmate.agent import sound, discovery, initiative, work_review

    key = "bot", scope[1]
    await seed(key)
    await heard(key[1], "设计的东西")
    clock = initiative.utcnow()
    exchange = AsyncMock(return_value=("pending", b""))
    monkeypatch.setattr(sound, "available", lambda: True)
    monkeypatch.setattr(sound, "exchange", exchange)
    explorer.decisions.extend(
        [
            (
                "finish",
                {
                    "initiative": {
                        "kind": "wish",
                        "title": "一瞬",
                        "thought": "刚想到的",
                        "basis": ["初稿", "第二稿"],
                        "goal": "思考空间",
                        "after_minutes": 240,
                        "signals": ["空间变化"],
                        "next_step": "接着换一个方向",
                        "show": "先听听",
                        "work": json.dumps({"kind": "effect", "description": "不同层次", "seconds": 2}),
                        "form": {"medium": "sound", "alternative": "txt", "why": "时间上的错位"},
                    }
                },
            ),
            (
                "finish",
                {
                    "impulse": {
                        "review": {"keep": "有段落间的对比", "taste": "转折处留空"},
                        "show": "我让它自己停了一下",
                        "entry": "看看能不能接上",
                    }
                },
            ),
        ]
    )
    await discover(key[1])
    original = await saved(key, "一瞬")
    assert original is not None
    assert len(explorer.inputs) == 1
    assert not original.share
    later = clock + timedelta(minutes=4)
    monkeypatch.setattr(initiative, "utcnow", lambda: later)
    monkeypatch.setattr(discovery, "utcnow", lambda: later)
    (wake,) = [w for w in await initiative.due_wakes(["bot"], later) if w.key == key]
    assert wake.discovery
    await discovery.discover_interests(*key, platform="OneBot V11", request_id=None, wake=wake)
    assert len(explorer.inputs) == 1
    assert not await initiative.pending_shares([key], later)
    later += timedelta(minutes=5)
    exchange.return_value = ("ready", b"from-generated-file")
    wav = MagicMock()
    wav.getnchannels.return_value, wav.getframerate.return_value = 1, 8000
    wav.getsampwidth.return_value, wav.getnframes.return_value = 2, 16000
    wav.readframes.return_value = bytes.fromhex("8801") * 16000
    monkeypatch.setattr(work_review.wave, "open", MagicMock(return_value=MagicMock(__enter__=lambda _: wav)))
    (wake,) = [w for w in await initiative.due_wakes(["bot"], later) if w.key == key]
    for _ in range(2):
        await discovery.discover_interests(*key, platform="OneBot V11", request_id=None, wake=wake)
    assert len(explorer.inputs) == 2
    assert "时长秒" in explorer.inputs[-1]
    assert "未听音" in explorer.inputs[-1]
    assert sum(bool(c.args[1]) for c in exchange.await_args_list) == 1
    current = await saved(key, "一瞬")
    assert current is not None
    assert current.wake_at == original.wake_at
    assert current.next_step == original.next_step
    assert current.share == "我让它自己停了一下"
    (offer,) = await initiative.pending_shares([key], later)
    assert "不同层次" not in offer.proposal
    assert "转折处留空" not in offer.proposal
    assert not [w for w in await initiative.due_wakes(["bot"], later) if w.key == key]
    assert await initiative.note_topic(key, "空间变化可以怎么做", later)
    (signal,) = [w for w in await initiative.due_wakes(["bot"], later) if w.key == key]
    assert signal.reason == "explore_topic"
    assert await initiative.claim_wake(signal, later)


async def test_public_project_remembers_what_worked_but_offers_only_the_approved_edition(explorer, notebook):
    from datetime import datetime, timedelta

    from nonebot_plugin_ai_groupmate.agent import public_discovery as public

    now = datetime.now()
    explorer.decisions.extend(
        [
            ("choose_public_query", {"query": "建筑透视"}),
            ("remember_public_interest", {"source": 1, "thought": "方向重合", "goal": "给空间加个折角"}),
            (
                "choose_public_query",
                {
                    "mode": "develop",
                    "query": "折起一层",
                    "follow": 1,
                    "draft": {
                        "source": 0,
                        "thought": "这次可以掀开了",
                        "work": "<details><summary>开</summary>另一层</details>",
                        "form": {"medium": "html", "alternative": "svg", "why": "亲手揭开更好"},
                    },
                },
            ),
            (
                "consider_sharing",
                {"review": {"keep": "里面多了一层", "taste": "我喜欢故意藏一点"}, "show": "这里面还能打开"},
            ),
            ("choose_public_query", {"query": ""}),
        ]
    )
    await public.poll_public_discovery(now=now - timedelta(hours=16))
    await public.poll_public_discovery(now=now - timedelta(hours=8))
    assert "保留的原生交互元素" in explorer.inputs[-1]
    assert "亲手揭开更好" in explorer.inputs[-1]
    await public.poll_public_discovery(now=now)
    assert "我喜欢故意藏一点" in explorer.inputs[-1]
    assert "我喜欢故意藏一点" not in await public.public_interest_context("bot")
    revision = (await public.pending_openings(["bot"], now))["bot"]
    proposal = await public.claim_opening("bot", revision, now)
    assert "里面还能打开" in proposal
    assert "故意藏" not in proposal
    assert "亲手揭开" not in proposal
    shared = await public.shared_edition("bot", revision)
    assert shared is not None
    assert "故意藏" not in str(shared)
    assert shared.edition["format"] == "html"


async def test_second_version_can_wait_for_an_occasion_and_compare_real_results(explorer, scope):
    from datetime import timedelta

    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, claim_share, pending_shares

    key = "bot", scope[1]
    await seed(key)
    await heard(key[1], "有别的角度吗")
    for first in (True, False):
        work = {
            "kind": "view",
            "title": "半场",
            "thought": "少一点" if first else "多一点",
            "work": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 40"><rect width="'
            + ("20" if first else "60")
            + '" height="40" fill="red"/></svg>',
            "form": {"medium": "svg", "alternative": "txt", "why": "横着看"},
        }
        if first:
            work.update(basis=["初稿", "第二稿"], goal="不平衡", drive="好奇左右差多少")
        choice: dict = {"review": {"keep": "刻意的反差", "taste": "喜欢差距"}}
        if not first:
            choice.update(show="这次半边都满了", occasion="碰到也喜欢比较布局的人一起聊的时候")
        explorer.decisions.extend([("finish", {"initiative": work}), ("finish", {"impulse": choice})])
        await discover(key[1])
    assert "上次实查" in explorer.inputs[-1]
    assert "喜欢差距" in explorer.inputs[-1]
    now = utcnow()
    (wake,) = await pending_shares([key], now)
    assert "比较布局" in wake.proposal
    assert "喜欢差距" not in wake.proposal
    assert await claim_share(wake, now, wait_minutes=60)
    assert not await pending_shares([key], now + timedelta(minutes=59))
    (later,) = await pending_shares([key], now + timedelta(minutes=61))
    assert "比较布局" in later.proposal


async def test_feedback_on_a_specific_edition_survives_another_share_without_inventing_approval(
    scope, monkeypatch, tmp_path
):
    from datetime import timedelta

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent.feedback import (
        record_post,
        save_reaction,
        recent_feedback,
        response_samples,
        proposal_preference,
    )
    from nonebot_plugin_ai_groupmate.agent.initiative import utcnow, claim_share, pending_shares, prepare_initiative

    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    key: tuple[str, str] = scope
    await seed(key)
    now = utcnow()
    platform = "OneBot V11"
    for i, body in enumerate(("第一道折痕在左边", "第二道折痕在中间")):
        await note(
            key, "小册", f"第{i + 1}次", goal="找出变化", basis=["初稿", "第二稿"], work=body, invite="想看另一面吗"
        )
        (offer,) = await pending_shares([key], utcnow())
        if i:
            history = await recent_feedback(key, platform)
            assert proposal_preference(history, offer.proposal) > 0
        assert await claim_share(offer, utcnow())
        message = str(812320 + i)
        await record_post(
            key,
            platform,
            message,
            body,
            title="小册",
            opening=True,
            revision=offer.revision,
            now=now - timedelta(minutes=45 - i * 20),
        )
        if i == 0:
            reply = await heard(key[1], "还想看下一版", age=0.65, reply_to_id=message, bot_id=key[0])
            await response_samples(key, platform, message, utcnow())
            await save_reaction(key, platform, message, "request_next", reply)
    _, private = await prepare_initiative(
        key[0], key[1], [], request_id=None, bot_name="光", discovery=True, platform=platform, focus="小册"
    )
    assert "第1版邀请的直接回应" in private
    assert "主动想要新版或续作" in private
    assert "第2版邀请的直接回应" in private
    assert "反馈不足" in private
    monkeypatch.setattr(agent.plugin_config, "initiative_bot_ids", ["2840123"])
    _, revised = await prepare_initiative(
        key[0], key[1], [], request_id=None, bot_name="光", discovery=True, platform=platform, focus="小册"
    )
    assert "主动想要新版或续作" not in revised


async def test_account_recording_needs_review_not_just_a_brief(explorer, notebook, monkeypatch):
    from datetime import datetime, timedelta
    from unittest.mock import AsyncMock, MagicMock

    from nonebot_plugin_ai_groupmate import plugin_config
    from nonebot_plugin_ai_groupmate.agent import sound, work_review, public_discovery as public

    monkeypatch.setattr(plugin_config, "creative_audio_input_enabled", True)
    monkeypatch.setattr(sound, "available", lambda: True)
    exchange = AsyncMock(return_value=("pending", b""))
    monkeypatch.setattr(sound, "exchange", exchange)
    now = datetime.now()
    explorer.decisions.extend(
        [
            ("choose_public_query", {"query": "山里的回声"}),
            ("remember_public_interest", {"source": 1, "thought": "远近有别", "goal": "想试试空间的反差"}),
            (
                "choose_public_query",
                {
                    "query": "传过另一边",
                    "mode": "develop",
                    "follow": 1,
                    "draft": {
                        "source": 0,
                        "thought": "先试一段",
                        "show": "好想给大家听",
                        "form": {"medium": "sound", "alternative": "svg", "why": "距离逐渐变化"},
                        "work": json.dumps({"kind": "effect", "description": "远近变化", "seconds": 2}),
                    },
                },
            ),
            ("consider_sharing", {"review": {"keep": "层次有区别", "taste": "喜欢拉开距离"}, "show": "这次突然凑近了"}),
        ]
    )
    for age in (24, 16, 8):
        await public.poll_public_discovery(now=now - timedelta(hours=age))
    assert not await public.pending_openings(["bot"], now)
    assert len(explorer.inputs) == 3
    exchange.return_value = ("ready", b"validated-sound")
    wav = MagicMock()
    wav.getnchannels.return_value, wav.getframerate.return_value = 1, 8000
    wav.getsampwidth.return_value, wav.getnframes.return_value = 2, 16000
    wav.readframes.return_value = bytes.fromhex("8801") * 16000
    monkeypatch.setattr(work_review.wave, "open", MagicMock(return_value=MagicMock(__enter__=lambda _: wav)))
    await public.poll_public_discovery(now=now)
    assert "input_audio" in explorer.inputs[-1]
    revision = (await public.pending_openings(["bot"], now))["bot"]
    proposal = await public.claim_opening("bot", revision, now)
    assert "这次突然凑近了" in proposal
    assert "远近变化" not in proposal
    assert "喜欢拉开距离" not in proposal
    assert sum(bool(c.args[1]) for c in exchange.await_args_list) == 1
