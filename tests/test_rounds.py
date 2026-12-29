"""Group interaction tests through the message handler, Agent and local delivery seams."""

from uuid import uuid4

import pytest
from agent_fixtures import explorer as explorer
from test_inbound_conversation import deliver_message as deliver_message
from nonebot.adapters.onebot.v11 import Message, MessageSegment


async def test_bare_mention_is_a_direct_turn_even_when_adapter_removed_it(deliver_message):
    from sqlalchemy import select
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import ChatHistory

    deliver, queued, _ = deliver_message
    room = uuid4().hex
    original = Message([MessageSegment.at("bot-1"), MessageSegment.text("  ")])
    for _ in range(2):
        await deliver(room, "98901", "", original_message=original)
    await deliver(room, "98902", "", original_message=original, bot_id="bot-2")
    await deliver(room, "98903", "", original_message=original, user_id="bot-2")
    await deliver(room, "98904", "", addressed=True)
    assert queued.await_count == 1
    request = queued.await_args.args[1]
    assert request.is_tome
    assert request.cues == ("mention",)
    assert request.message_id == "98901"
    async with get_session() as db:
        rows = (await db.scalars(select(ChatHistory).where(ChatHistory.session_id == room))).all()
    assert sum("id: 98901" in row.content for row in rows) == 1


async def test_rule_change_and_signal_arrive_together_in_order(deliver_message, monkeypatch):
    from types import SimpleNamespace

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.message_batching import InputBatcher

    deliver, queued, _ = deliver_message
    room = uuid4().hex
    now = [0.0]
    batcher = InputBatcher(clock=lambda: now[0])
    monkeypatch.setattr(plugin, "_input_batcher", batcher)
    monkeypatch.setattr(plugin.plugin_config, "group_message_debounce_seconds", 1.0)
    try:
        reply = SimpleNamespace(sender=SimpleNamespace(user_id="bot-1"), message_id="777")
        await deliver(room, "501", "换个方式，下次我直接叫你", addressed=True, reply=reply)
        await deliver(room, "502", "", original_message=Message(MessageSegment.at("bot-1")))
        assert len(batcher.pending) == 1
        now[0] += 5
        for item in batcher.pending.values():
            item.changed.set()
        import asyncio

        await asyncio.gather(*batcher.tasks)
    finally:
        await batcher.close()
    request = queued.await_args.args[1]
    assert [mid for mid, _ in request.input_batch] == ["501", "502"]
    assert request.cues == ("mention",)
    assert request.reply_to_id == "777"


@pytest.fixture
def play(deliver_message, explorer, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from nonebot_plugin_alconna import UniMessage

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.reply_guard import activate_request_id, deactivate_request_id

    deliver, queued, _ = deliver_message
    sent = []

    async def intercept(message, **kwargs):
        sent.append((kwargs["target"].id, str(message)))
        return SimpleNamespace(msg_ids=[{"message_id": str(uuid4().int)[:10]}])

    monkeypatch.setattr(UniMessage, "send", intercept)
    monkeypatch.setattr(plugin.plugin_config, "global_model_daily_group_limit_enabled", False)
    monkeypatch.setattr(plugin.plugin_config, "initiative_enabled", False)
    monkeypatch.setattr(plugin.plugin_config, "proactive_observation_enabled", False)
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda _: 0)
    monkeypatch.setattr(plugin, "adapter_name", lambda b: "OneBot V11")
    monkeypatch.setattr(plugin, "check_if_should_reply", AsyncMock(return_value=False))
    group = uuid4().hex

    async def run(request=None):
        request = request or queued.await_args.args[1]
        request.bot.adapter = SimpleNamespace(get_name=lambda: "OneBot V11")
        await activate_request_id(group, request.request_id)
        try:
            await plugin._execute_reply_request_inner(request)
        finally:
            await deactivate_request_id(group, request.request_id)

    async def start(signal="poke"):
        await deliver(group, "901", "我们轮流出题，你先准备好，等我发信号再出题", addressed=True)
        explorer.decisions.append(
            (
                "reply_user",
                {
                    "content": "准备好了",
                    "next_step": "end",
                    "next_turn": {
                        "signal": signal,
                        "progress": "每次轮流出题，我先出第一题。",
                        "prepared": "什么没有脚却会跑？",
                    },
                },
            )
        )
        await run()
        assert sent == [(group, "准备好了")]
        assert "next_turn" in explorer.schemas[-1]["reply_user"]["properties"]
        return queued.await_args.args[1]

    return SimpleNamespace(
        group=group, run=run, sent=sent, start=start, queued=queued, model=explorer, deliver=deliver, plugin=plugin
    )


async def test_chat_curiosity_is_private_and_born_in_a_confirmed_reply(play, tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent import roaming
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary

    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(play.plugin.plugin_config, "initiative_enabled", True)
    monkeypatch.setattr(play.plugin.plugin_config, "exploration_mode", "preview")
    monkeypatch.setattr(play.plugin.plugin_config, "reply_probability", 0.05)
    await play.deliver(play.group, "811", "天文摄影拍星轨怎么控制曝光，我家阳台太亮了", addressed=True)
    reply = "我更想看短曝光叠出来的星轨"
    play.model.decisions.append(
        (
            "reply_user",
            {
                "content": reply,
                "next_step": "end",
                "curiosity": {"subject": "天文摄影", "aspect": "星轨曝光"},
            },
        )
    )
    await play.run()
    assert play.sent == [(play.group, reply)]
    assert "curiosity" in play.model.schemas[-1]["reply_user"]["properties"]
    book = await Diary(tmp_path, "bot-1").read()
    assert [(i.subject, i.aspect) for i in book.interests] == [("天文摄影", "星轨曝光")]
    assert not book.history
    assert all(x not in book.model_dump_json() for x in (play.group, "阳台", reply))

    model = AsyncMock(
        side_effect=[
            {"action": "search", "queries": ["无关主题", "天文摄影 星轨曝光 多张合成"]},
            {"action": "rest", "minutes": 60},
        ]
    )
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(roaming, "decide", model)
    monkeypatch.setattr(roaming, "public_search", search)
    monkeypatch.setattr(play.plugin, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(play.plugin, "get_bots", lambda: {"bot-1": object()})
    await play.plugin._explore_public_sources()
    search.assert_awaited_once_with("天文摄影 星轨曝光 多张合成")
    assert all(c.args[0] == roaming.READING for c in model.await_args_list)
    assert all(x not in str(model.await_args_list) for x in (play.group, "阳台", reply, book.interests[0].room))
    assert play.sent == [(play.group, reply)]


@pytest.mark.parametrize("mode", ["off", "private", "paused", "silent", "missing_receipt"])
async def test_no_interest_without_an_enabled_group_exchange(play, tmp_path, monkeypatch, mode):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent.curiosity import Diary

    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    cfg = play.plugin.plugin_config
    monkeypatch.setattr(cfg, "initiative_enabled", True)
    monkeypatch.setattr(cfg, "exploration_mode", "off" if mode == "off" else "share")
    monkeypatch.setattr(cfg, "reply_probability", 0 if mode == "paused" else 0.05)
    await play.deliver(play.group, "812", "丝网印刷是怎么套色的", addressed=True, is_private=mode == "private")
    if mode == "missing_receipt":
        monkeypatch.setattr(UniMessage, "send", AsyncMock(return_value=SimpleNamespace(msg_ids=[])))
    curiosity = {"subject": "丝网印刷", "aspect": "套色"}
    if mode == "silent":
        play.model.decisions.append(("finish", {"curiosity": curiosity}))
    else:
        play.model.decisions.append(("reply_user", {"content": "要先对齐套色标记", "curiosity": curiosity}))
    await play.run()
    assert play.model.schemas
    if mode in ("off", "private", "paused"):
        assert "curiosity" not in play.model.schemas[-1]["reply_user"]["properties"]
    assert not (await Diary(tmp_path, "bot-1").read()).interests


async def test_prepared_answer_only_on_real_participants_poke_then_short_followup(play, judge):
    from types import SimpleNamespace

    first = await play.start()
    plugin = play.plugin
    event = {
        "notice_type": "notify",
        "sub_type": "poke",
        "target_id": "bot-1",
        "user_id": first.user_id,
        "self_id": "bot-1",
        "group_id": play.group,
        "time": 100,
    }
    for change in [
        {"target_id": "other"},
        {"group_id": None},
        {"group_id": "other"},
        {"user_id": "bot-2"},
        {"user_id": "other"},
        {"self_id": "bot-2"},
        {"sub_type": "other"},
    ]:
        await plugin.handle_group_poke(
            first.bot, SimpleNamespace(**(event | change)), first.session, first.interface
        )
    assert play.queued.await_count == 1
    for _ in range(2):
        await plugin.handle_group_poke(first.bot, SimpleNamespace(**event), first.session, first.interface)
    assert play.queued.await_count == 2
    await play.run()
    assert play.sent[-1] == (play.group, "什么没有脚却会跑？")
    assert len(play.model.inputs) == 1
    await plugin.handle_group_poke(
        first.bot, SimpleNamespace(**(event | {"time": 101})), first.session, first.interface
    )
    assert play.queued.await_count == 2
    await play.deliver(play.group, "902", "水")
    assert play.queued.await_count == 3
    play.model.decisions.append(
        ("reply_user", {"content": "对啦", "next_step": "end", "next_turn": {"signal": "end"}})
    )
    await play.run()
    assert "每次轮流出题" in play.model.inputs[-1]
    assert "水" in play.model.inputs[-1]
    assert play.sent[-1] == (play.group, "对啦")


async def test_bare_mention_consumes_one_prepared_reply_without_reasking_model(play, judge):
    first = await play.start(signal="mention")
    await play.deliver(play.group, "903", "", original_message=Message(MessageSegment.at(first.bot.self_id)))
    await play.run()
    assert play.sent == [(play.group, "准备好了"), (play.group, "什么没有脚却会跑？")]
    assert len(play.model.inputs) == 1


@pytest.fixture
def judge(play, monkeypatch):
    from unittest.mock import AsyncMock

    from nonebot_plugin_ai_groupmate import agent

    model = AsyncMock(return_value={"recipient": "bot", "should_reply": True, "continues_bot_conversation": True})
    monkeypatch.setattr(play.plugin, "check_if_should_reply", agent.check_if_should_reply)
    monkeypatch.setattr(play.plugin.plugin_config, "gatekeeper_provider", "decisions")
    monkeypatch.setattr(agent, "classify_decisions", model)
    return model


async def test_can_follow_up_without_at_after_a_gap_and_many_other_messages(play, judge, monkeypatch):
    import json

    from nonebot_plugin_ai_groupmate.agent import rounds

    plugin = play.plugin
    now = [1000.0]
    monkeypatch.setattr(rounds, "monotonic", lambda: now[0])
    await play.deliver(play.group, "110", "咱们一起编一段故事，我选结局", addressed=True)
    play.model.decisions.append(("reply_user", {"content": "进森林还是沿着河走？", "next_step": "end"}))
    await play.run()
    assert len(play.sent) == 1
    # Longer than both the normal admission window and the model's group history.
    plugin._continuous_conversation_until.clear()
    now[0] += 1200
    for n in range(25):
        await play.deliver(play.group, str(n + 500), "我聊自己的事情", user_id="somebody")
    await play.deliver(play.group, "210", "第二个", bot_id="bot-2")
    await play.deliver(play.group + "-other", "211", "第二个")
    assert play.queued.await_count == 1
    await play.deliver(play.group, "212", "第二个")
    assert play.queued.await_count == 2
    assert play.queued.await_args.args[1].is_continuous
    play.model.decisions.append(("reply_user", {"content": "河边有个旧渡口。", "next_step": "end"}))
    await play.run()
    assert len(play.sent) == 2
    context = json.loads(judge.await_args.args[2])
    assert "沿着河走" not in str(context["recent_messages"])
    assert "沿着河走" in str(context["interaction"])
    assert "沿着河走" in play.model.inputs[-1]
    assert "第二个" in play.model.inputs[-1]
    # Successful turns slide the window. Talking to somebody else cannot keep it alive.
    now[0] += 1200
    plugin._continuous_conversation_until.clear()
    judge.return_value = {"recipient": "other", "should_reply": True, "continues_bot_conversation": False}
    await play.deliver(play.group, "213", "小林你去吃饭没")
    assert play.queued.await_count == 3
    await play.run()
    assert len(play.sent) == 2
    assert not plugin._continuous_conversation_until
    now[0] += 601
    await play.deliver(play.group, "214", "后续呢")
    assert play.queued.await_count == 3


@pytest.mark.parametrize("kind", ["mention", "quote"])
async def test_ambiguous_cue_asks_judge_instead_of_always_answering(play, judge, kind):
    import json
    from types import SimpleNamespace

    judge.return_value = {"recipient": "bot", "should_reply": False, "continues_bot_conversation": False}
    opts: dict = {"original_message": Message(MessageSegment.at("bot-1"))}
    if kind == "quote":
        from nonebot_plugin_orm import get_session

        from nonebot_plugin_ai_groupmate.model import ChatHistory

        async with get_session() as db:
            db.add(
                ChatHistory(
                    session_id=play.group,
                    user_id="咕咕",
                    user_name="咕咕",
                    content_type="bot",
                    content="id: 711\n我上周做了个纸飞机",
                )
            )
            await db.commit()
        for n in range(14):
            await play.deliver(play.group, str(n + 300), "旁支", user_id="other")
        opts["reply"] = SimpleNamespace(sender=SimpleNamespace(user_id="bot-1"), message_id="711")
        opts["original_message"] = Message([MessageSegment.reply(711), MessageSegment.at("bot-1")])
    await play.deliver(play.group, "781", "", **opts)
    assert play.queued.await_count == 1
    await play.run()
    evidence = json.loads(judge.await_args.args[2])["interaction"]
    assert evidence["signals"] == [kind]
    if kind == "quote":
        assert "纸飞机" in str(evidence)
    assert not play.model.inputs
    assert not play.sent
    assert not play.plugin._continuous_conversation_until


async def test_a_standalone_at_can_be_a_real_followup_without_an_explicit_plan(play, judge):
    await play.deliver(play.group, "221", "听我发信号再接下一句", addressed=True)
    play.model.decisions.append(("reply_user", {"content": "我等着", "next_step": "end"}))
    await play.run()
    play.plugin._continuous_conversation_until.clear()
    await play.deliver(play.group, "222", "", original_message=Message(MessageSegment.at("bot-1")))
    play.model.decisions.append(("reply_user", {"content": "河流带走了那个名字", "next_step": "end"}))
    await play.run()
    judge.assert_awaited_once()
    assert play.sent[-1][1] == "河流带走了那个名字"
    assert play.model.tools[-1] == {"reply_user", "finish"}
    play.queued.reset_mock()
    await play.deliver(play.group, "223", "这句接得真好，下一句呢", user_id="another-member")
    play.queued.assert_awaited_once()
    assert play.queued.await_args.args[1].is_continuous


async def test_longer_context_respects_user_stop_and_config_switch(play):
    await play.start()
    await play.deliver(play.group, "231", "别插话")
    await play.deliver(play.group, "232", "继续")
    assert play.queued.await_count == 1
    assert not play.plugin._is_continuous_conversation(play.group, "bot-1")


async def test_decision_history_appends_across_silences_and_resets_in_chunks(play, judge):
    import os
    import json

    await play.deliver(play.group, "900", "帮我想个标题，等我把要求说完", addressed=True)
    play.model.decisions.append(("reply_user", {"content": "好，听你的。", "next_step": "end"}))
    await play.run()
    judge.return_value = {"recipient": "bot", "should_reply": False, "continues_bot_conversation": False}
    for i in range(16):
        await play.deliver(play.group, str(910 + i), f"第{i}条要求，还没有讲完")
        await play.run()
    assert len(play.sent) == 1
    assert judge.await_count == 16
    prev_policy, prev = judge.await_args_list[-2].args[1:]
    policy, latest = judge.await_args_list[-1].args[1:]
    assert prev_policy == policy
    data = json.loads(latest)
    assert len(data["recent_messages"]) > 12
    assert data["recent_messages"][-2]["handling"] == "silent"
    assert "第0条要求" in latest
    # Changing group participation or a new speaker must not invalidate previous messages.
    prefix = os.path.commonprefix((prev, latest))
    assert "第14条要求" in prefix
    assert "第15条要求" not in prefix
    assert "第15条要求" in data["latest_message"]["text"]

    # The same room prefix is also the evidence for a new speaker's follow-up.
    judge.return_value = {"recipient": "bot", "should_reply": True, "continues_bot_conversation": True}
    await play.deliver(play.group, "930", "你刚答应想的标题能给几个备选吗", user_id="another-member")
    play.model.decisions.append(("reply_user", {"content": "可以，等他说完我给三个。"}))
    await play.run()
    assert play.sent[-1] == (play.group, "可以，等他说完我给三个。")


async def test_gate_prefix_survives_speaker_switch_and_respects_edits():
    import os
    import json

    from test_turn_addressing import row

    from nonebot_plugin_ai_groupmate.agent.turn_context import build_turn_context

    key = ("bot", uuid4().hex)
    rows = []
    prompts = []
    for i in range(1, 68):
        user = "甲" if i % 2 else "乙"
        rows.append(row(i, user, f"id: {i}\n群里的第{i}句"))
        prompts.append(
            build_turn_context(
                rows[-48:],
                user_id=user,
                user_name=user,
                current_text=f"群里的第{i}句",
                message_id=str(i),
                window_key=key,
            )
        )
    assert "群里的第15句" in os.path.commonprefix(prompts[14:16])
    counts = [len(json.loads(p)["recent_messages"]) for p in prompts]
    assert 24 <= max(counts) <= 48
    assert sum(a > b for a, b in zip(counts, counts[1:])) <= 2
    rows[-2].content = "id: 66\n纠正后的说法"
    changed = build_turn_context(
        rows[-48:], user_id="甲", user_name="甲", current_text="群里的第67句", message_id="67", window_key=key
    )
    assert "群里的第66句" not in changed
    assert "纠正后的说法" in changed
    assert "群里的第67句" not in build_turn_context(
        rows[-48:], user_id="乙", user_name="乙", current_text="纠正后的说法", message_id="66", window_key=key
    )


async def test_armed_signal_still_obeys_current_judgement_and_never_gives_judge_the_answer(play, judge):
    from nonebot_plugin_ai_groupmate.agent import rounds

    first = await play.start(signal="mention")
    judge.return_value = {"recipient": "bot", "should_reply": False, "continues_bot_conversation": False}
    key = (first.bot.self_id, play.group, first.user_id)
    for index in range(2):
        await play.deliver(play.group, str(993 + index), "", original_message=Message(MessageSegment.at("bot-1")))
        await play.run()
        assert "什么没有脚却会跑" not in judge.await_args.args[2]
        if index == 0:
            assert len(play.sent) == 1
            waiting = rounds.lookup(key)
            assert waiting
            assert waiting.prepared
            judge.return_value = {"recipient": "bot", "should_reply": True, "continues_bot_conversation": True}
    assert len(play.sent) == 2
    assert "什么没有脚却会跑" in play.sent[-1][1]


async def test_can_silently_prepare_the_next_round_and_use_a_new_signal(play, judge):
    await play.start(signal="mention")
    await play.deliver(play.group, "811", "", original_message=Message(MessageSegment.at("bot-1")))
    await play.run()
    await play.deliver(play.group, "812", "水。下一轮等我拍你再说")
    play.model.decisions.append(
        (
            "finish",
            {
                "next_turn": {
                    "signal": "poke",
                    "progress": "第一轮答对，下一轮换个形式。",
                    "prepared": "画一条没有终点的线",
                }
            },
        )
    )
    await play.run()
    assert len(play.sent) == 2
    assert "什么没有脚却会跑" in play.model.inputs[-1]
    from types import SimpleNamespace

    request = play.queued.await_args.args[1]
    notice = SimpleNamespace(
        notice_type="notify",
        sub_type="poke",
        target_id="bot-1",
        user_id=request.user_id,
        self_id="bot-1",
        group_id=play.group,
        time=102,
    )
    await play.plugin.handle_group_poke(request.bot, notice, request.session, request.interface)
    assert play.queued.await_count == 4
    await play.run()
    await play.run()
    assert [text for _, text in play.sent] == ["准备好了", "什么没有脚却会跑？", "画一条没有终点的线"]


async def test_no_new_window_when_conversation_is_disabled(play, monkeypatch):
    await play.start()
    monkeypatch.setattr(play.plugin.plugin_config, "continuous_conversation_minutes", 0)
    await play.deliver(play.group, "813", "普通群聊")
    assert play.queued.await_count == 1


async def test_room_stop_skips_another_members_queued_message_before_judging(play, flash_judge):
    await play.deliver(play.group, "814", "帮忙挑个标题", addressed=True)
    await play.deliver(play.group, "815", "那也帮我看看吧", user_id="guest")
    request = play.queued.await_args.args[1]
    assert request.is_continuous
    await play.deliver(play.group, "816", "别插话")
    judge = flash_judge("request")
    await play.run(request)
    judge.assert_not_awaited()
    assert not play.sent


async def test_stale_or_other_peoples_signals_cannot_spend_a_prepared_line(play, judge, monkeypatch):
    from types import SimpleNamespace

    from nonebot_plugin_ai_groupmate.agent import rounds

    now = [1000.0]
    monkeypatch.setattr(rounds, "monotonic", lambda: now[0])
    first = await play.start()
    for who in ("other", first.user_id):
        session = SimpleNamespace(**{**vars(first.session), "user": SimpleNamespace(id=who, name=who)})
        event = SimpleNamespace(
            notice_type="notify",
            sub_type="poke",
            target_id="bot-1",
            user_id=who,
            self_id="bot-1",
            group_id=play.group,
            time=45,
        )
        await play.plugin.handle_group_poke(first.bot, event, session, first.interface)
    assert play.queued.await_count == 2
    now[0] += rounds.TTL + 1
    await play.run()
    assert len(play.sent) == 1
    judge.assert_not_awaited()


async def test_real_quote_without_text_uses_its_specific_message_receipt(play, judge):
    from types import SimpleNamespace

    from nonebot_plugin_ai_groupmate.agent import rounds

    first = await play.start(signal="quote")
    ready = rounds.lookup(("bot-1", play.group, first.user_id))
    assert ready
    assert ready.quote_id
    for mid in ("555", ready.quote_id):
        reply = SimpleNamespace(sender=SimpleNamespace(user_id="bot-1"), message_id=mid)
        judge.return_value = {
            "recipient": "bot",
            "should_reply": mid == ready.quote_id,
            "continues_bot_conversation": True,
        }
        await play.deliver(play.group, "880" + mid, "", reply=reply)
        await play.run()
    assert play.sent == [(play.group, "准备好了"), (play.group, "什么没有脚却会跑？")]
    assert len(play.model.inputs) == 1


async def test_at_with_words_is_an_ordinary_request(play, judge):
    await play.start(signal="mention")
    message = Message(MessageSegment.at("bot-1")) + MessageSegment.text(" 我们先换规则")
    await play.deliver(play.group, "800", "我们先换规则", original_message=message)
    assert not play.queued.await_args.args[1].cues
    play.model.decisions.append(
        ("reply_user", {"content": "要换成哪种？", "next_step": "end", "next_turn": {"signal": "end"}})
    )
    await play.run()
    judge.assert_not_awaited()
    assert play.sent[-1][1] == "要换成哪种？"


@pytest.fixture
def flash_judge(play, monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from langchain_core.messages import AIMessage

    from nonebot_plugin_ai_groupmate import agent

    model = AsyncMock()
    monkeypatch.setattr(agent, "get_gatekeeper_model", lambda: SimpleNamespace(ainvoke=model))
    monkeypatch.setattr(play.plugin, "check_if_should_reply", agent.check_if_should_reply)
    monkeypatch.setattr(agent.plugin_config, "gatekeeper_provider", "flash")

    def choose(action, anchor=""):
        model.return_value = AIMessage(content=json.dumps({
            "intent": "followup" if action == "reply" else action, "anchor": anchor,
        }))
        return model

    return choose


async def test_another_member_can_join_the_group_turn_without_borrowing_the_first_members_agreement(play, flash_judge):
    import json

    await play.start("mention")
    play.queued.reset_mock()
    model = flash_judge("request")
    await play.deliver(play.group, "902", "那我也来，咕咕能先讲下规则吗", user_id="newcomer")
    play.queued.assert_awaited_once()
    play.model.decisions.append(("reply_user", {"content": "轮流出题，猜中就换人。"}))
    await play.run()
    context = json.loads(model.await_args.args[0][-1].content)
    assert context["latest_message"]["speaker_id"] == "newcomer"
    assert any(row.get("role") == "self_bot" for row in context["recent_messages"])
    assert "agreement" not in context.get("interaction", {})
    assert "links" not in context.get("interaction", {})
    assert "什么没有脚却会跑" not in str(context)
    assert play.sent[-1] == (play.group, "轮流出题，猜中就换人。")


@pytest.mark.parametrize(("intent", "text"), [
    ("request", "那咕咕也帮我想个标题吧"),
    ("group", "大家最近都在看什么"),
    ("skip", "我把那份文件发给你了，小王"),
])
async def test_new_speaker_during_first_request_still_needs_a_bot_directed_intent(play, flash_judge, intent, text):
    await play.deliver(play.group, "8001", "帮忙整理一下这份材料", addressed=True)
    play.queued.reset_mock()
    judge = flash_judge(intent)
    await play.deliver(play.group, "8002", text, user_id="guest")
    play.queued.assert_awaited_once()
    play.model.decisions.append(("reply_user", {"content": "叫《雨夜寄信》怎么样？"}))
    await play.run()
    judge.assert_awaited_once()
    assert play.sent == ([(play.group, "叫《雨夜寄信》怎么样？")] if intent == "request" else [])


async def test_flash_preparation_cannot_speak_and_can_be_released_once(play, flash_judge):
    from nonebot_plugin_ai_groupmate.agent import rounds

    initial = await play.start("message")
    key = ("bot-1", play.group, initial.user_id)
    await play.deliver(play.group, "902", "改成轻松点的，等我示意再给")
    flash_judge("prepare")
    play.model.decisions.append(("finish", {"next_turn": {
        "signal": "mention", "progress": "等待对方示意", "prepared": "我是一只不赶时间的表。",
    }}))
    await play.run()
    assert play.model.tools[-1] == {"finish"}
    assert len(play.sent) == 1
    waiting = rounds.lookup(key)
    assert waiting is not None
    assert waiting.prepared
    await play.deliver(play.group, "903", "", original_message=Message(MessageSegment.at("bot-1")))
    model = flash_judge("reply")
    await play.run()
    assert play.sent[-1][1] == "我是一只不赶时间的表。"
    assert "不赶时间" not in model.await_args.args[0][-1].content
    consumed = rounds.lookup(key)
    assert consumed is not None
    assert not consumed.prepared


async def test_silent_note_reaches_later_turn_without_rewriting_chat_prefix(play, flash_judge):
    import json

    await play.deliver(play.group, "610", "先听我把设计要求说完", addressed=True)
    play.model.decisions.append(("reply_user", {"content": "好，你说。", "next_step": "end"}))
    await play.run()
    model = flash_judge("note")
    await play.deliver(play.group, "611", "背景淡一点")
    await play.run()
    assert len(play.model.inputs) == 1
    before = json.loads(model.await_args.args[0][-1].content)
    flash_judge("reply")
    play.model.decisions.append(("reply_user", {"content": "浅色配深字吧", "next_step": "end"}))
    await play.deliver(play.group, "612", "那字用什么颜色？")
    await play.run()
    after = json.loads(model.await_args.args[0][-1].content)
    assert after["recent_messages"][:-1] == before["recent_messages"]
    assert "背景淡一点" in str(after["interaction"]["notes"])
    assert play.sent[-1][1] == "浅色配深字吧"
    await play.deliver(play.group, "613", "还有")
    flash_judge("skip")
    await play.run()
    assert not json.loads(model.await_args.args[0][-1].content)["interaction"].get("notes")


@pytest.mark.parametrize("anchor", ["", "100", "200", "999"])
async def test_unrelated_or_unverified_signal_cannot_start_a_request(play, flash_judge, anchor):
    await play.deliver(play.group, "100", "有人吗", user_id="someone-else")
    model = flash_judge("reply", anchor=anchor)
    await play.deliver(play.group, "200", "", original_message=Message(MessageSegment.at("bot-1")))
    await play.run()
    model.assert_awaited_once()
    assert not play.model.inputs


async def test_a_deliberately_silent_first_turn_can_collect_requirements(play, flash_judge):
    import json

    from nonebot_plugin_ai_groupmate.agent import rounds

    await play.deliver(play.group, "701", "我发齐所有条件再给我建议，先听我说", addressed=True)
    play.model.decisions.append(("finish", {}))
    await play.run()
    assert not play.sent
    request = play.queued.await_args.args[1]
    key = ("bot-1", play.group, request.user_id)
    assert len(rounds.note_ids(key, 30)) == 1
    assert not rounds.note_ids(("bot-2", play.group, request.user_id), 30)
    assert not rounds.note_ids(("bot-1", play.group, "other"), 30)
    assert not rounds.note_ids(("bot-1", "another-group", request.user_id), 30)
    model = flash_judge("note")
    await play.deliver(play.group, "702", "得能折起来")
    await play.run()
    assert len(play.model.inputs) == 1
    flash_judge("reply")
    await play.deliver(play.group, "703", "另外要轻。现在给我主意吧")
    play.model.decisions.append(("reply_user", {"content": "折叠纸凳？", "next_step": "end"}))
    await play.run()
    assert len(json.loads(model.await_args.args[0][-1].content)["interaction"]["notes"]) == 2
    assert not rounds.note_ids(key, 30)
    assert play.sent == [(play.group, "折叠纸凳？")]


async def test_invited_flash_conversation_still_observes_change_of_addressee(play, flash_judge):
    import json

    await play.deliver(play.group, "731", "接下来我们连续聊天", addressed=True)
    play.model.decisions.append(("reply_user", {"content": "行啊", "next_step": "end"}))
    await play.run()
    model = flash_judge("skip")
    await play.deliver(play.group, "732", "小李你带相机了吗")
    await play.run()
    assert json.loads(model.await_args.args[0][-1].content)["interaction"]["invited"]
    assert len(play.model.inputs) == 1


async def test_silent_graph_rejects_an_attempt_to_publish(play, flash_judge):
    await play.start("message")
    await play.deliver(play.group, "912", "先把线索藏好，等我提示")
    flash_judge("prepare")
    play.model.decisions.extend([
        ("reply_user", {"content": "提前泄漏", "next_step": "end"}),
        ("finish", {}),
    ])
    await play.run()
    assert play.model.tools[-1] == {"finish"}
    assert play.sent == [(play.group, "准备好了")]


async def test_notes_expire_individually_and_cancel_on_stop(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import rounds

    key = ("bot", uuid4().hex, "me")
    now = [1000.]
    monkeypatch.setattr(rounds, "monotonic", lambda: now[0])
    rounds.note(key, tuple(range(10)))
    assert rounds.note_ids(key, 30) == tuple(range(4, 10))
    now[0] += 50
    rounds.note(key, (10,))
    now[0] += 20
    assert rounds.note_ids(key, 1) == (10,)
    rounds.cancel(key)
    assert not rounds.note_ids(key, 30)


async def test_signal_anchor_requires_an_unspent_request_from_the_same_speaker(play, flash_judge):
    await play.deliver(play.group, "721", "等我叫你再说下文", addressed=True)
    play.model.decisions.append(("reply_user", {"content": "好，我先等你。", "next_step": "end"}))
    await play.run()
    for mid, anchor in [("722", "999"), ("723", "721"), ("724", "723")]:
        flash_judge("reply", anchor=anchor)
        if mid == "723":
            play.model.decisions.append(("reply_user", {"content": "后来起风了。", "next_step": "end"}))
        await play.deliver(play.group, mid, "", original_message=Message(MessageSegment.at("bot-1")))
        await play.run()
    assert len(play.model.inputs) == 2
    assert play.sent[-1][1] == "后来起风了。"


async def test_flash_reuses_the_same_prefix_when_participation_changes(monkeypatch):
    import os
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from test_turn_addressing import row
    from langchain_core.messages import AIMessage

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent.turn_context import build_turn_context

    mock = AsyncMock(
        return_value=AIMessage(
            content='{"recipient":"bot","should_reply":false,"continues_bot_conversation":false}'
        )
    )
    monkeypatch.setattr(agent, "get_gatekeeper_model", lambda: SimpleNamespace(ainvoke=mock))
    monkeypatch.setattr(agent.plugin_config, "gatekeeper_provider", "flash")
    key = ("bot", uuid4().hex)
    rows = []
    for n, state in enumerate(["正在接话", ""]):
        text = f"这里是第{n}句"
        rows.append(row(100 + n, "alice", f"id: {100 + n}\n{text}"))
        context = build_turn_context(
            rows,
            user_id="alice",
            user_name="A",
            current_text=text,
            message_id=str(100 + n),
            continuous=not state,
            window_key=key,
        )
        await agent.check_if_should_reply("", text, "miyuki", participation_context=state, turn_context=context)
    before, after = [call.args[0] for call in mock.await_args_list]
    assert before[0].content == after[0].content
    assert "这里是第0句" in os.path.commonprefix([before[1].content, after[1].content])
    assert json.loads(before[1].content)["participation"] == "正在接话"
    assert "正在接话" not in after[1].content


async def test_merged_followups_do_not_make_each_other_direct_calls(play, judge, monkeypatch):
    import json
    import asyncio

    from nonebot_plugin_ai_groupmate.message_batching import InputBatcher

    await play.start(signal="mention")
    judge.return_value = {"recipient": "other", "should_reply": True, "continues_bot_conversation": False}
    now = [100.0]
    batcher = InputBatcher(clock=lambda: now[0])
    monkeypatch.setattr(play.plugin, "_input_batcher", batcher)
    monkeypatch.setattr(play.plugin.plugin_config, "group_message_debounce_seconds", 1.0)
    try:
        await play.deliver(play.group, "948", "老张")
        await play.deliver(play.group, "949", "你下午到吗")
        now[0] += 2
        for item in batcher.pending.values():
            item.changed.set()
        await asyncio.gather(*batcher.tasks)
    finally:
        await batcher.close()
    request = play.queued.await_args.args[1]
    assert not request.is_tome
    assert request.is_continuous
    await play.run()
    assert "老张\n你下午到吗" in json.loads(judge.await_args.args[2])["latest_message"]["text"]
    assert len(play.sent) == 1


async def test_durable_group_burst_preserves_signal_without_inventing_one_for_old_jobs(monkeypatch):
    from dataclasses import replace

    from nonebot_plugin_orm import get_session
    from test_durable_group_queue import make_request

    from nonebot_plugin_ai_groupmate import durable_group_queue as queue
    from nonebot_plugin_ai_groupmate.model import GroupReplyJob

    group = str(int(uuid4().hex[:8], 16))
    first, _ = await queue.stage(make_request(group, 151), "以后只@一下")
    second, _ = await queue.stage(replace(make_request(group, 152), cues=("mention",)), "[单独@机器人]")
    assert first.durable_job_id
    assert second.durable_job_id
    await queue.recover_startup()
    monkeypatch.setattr(queue, "get_interface", lambda _: object())
    async with get_session() as db:
        job = await db.get(GroupReplyJob, second.durable_job_id)
        assert job
        recovered = queue.restore(job, second.bot)
        assert recovered.cues == ("mention",)
        assert [mid for mid, _ in recovered.input_batch] == ["151", "152"]
        job.payload.pop("cues")
        assert not queue.restore(job, second.bot).cues
    await queue.transition(second.durable_job_id, "queued", "cancelled")


async def test_queued_mention_cannot_reveal_a_later_round(play, judge):
    from nonebot_plugin_ai_groupmate.agent import rounds

    first = await play.start(signal="mention")
    await play.deliver(play.group, "909", "", original_message=Message(MessageSegment.at(first.bot.self_id)))
    previous = play.queued.await_args.args[1]
    await play.run(previous)
    await play.deliver(play.group, "910", "水，下一轮")
    play.model.decisions.append(
        ("finish", {"next_turn": {"signal": "mention", "progress": "第二题", "prepared": "这次轮到你提问"}})
    )
    await play.run()
    waiting = rounds.lookup(("bot-1", play.group, first.user_id))
    assert waiting
    assert waiting.prepared == "这次轮到你提问"
    # Duplicate dispatch after a different answer has been prepared.
    await play.run(previous)
    assert len(play.sent) == 2
    await play.deliver(play.group, "911", "", original_message=Message(MessageSegment.at(first.bot.self_id)))
    await play.run()
    assert play.sent[-1][1] == "这次轮到你提问"
    assert len(play.sent) == 3
