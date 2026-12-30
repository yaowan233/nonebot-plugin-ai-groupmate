import asyncio
import datetime
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("format_name", ["json", "xml"])
@pytest.mark.parametrize("addressed", [False, True])
async def test_share_card_is_stored_as_visible_text_without_forcing_reply(deliver_message, monkeypatch, tmp_path, format_name, addressed):
    from uuid import uuid4

    from sqlalchemy import select
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage
    from nonebot_plugin_alconna.uniseg import Hyper

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import ChatHistory

    monkeypatch.setattr(plugin, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(plugin, "_sample_proactive_reply_modes", lambda **_: (True, False, False))
    group = f"share-card-{uuid4()}"
    payload = '{"title":"卡片标题","desc":"短摘要","url":"https://example.com/story"}' if format_name == "json" else '<msg url="https://example.com/story"><title>卡片标题</title><summary>短摘要</summary></msg>'
    deliver, queued, images = deliver_message
    await deliver(group, "card-100", "", addressed=addressed, message=UniMessage([Hyper(format_name, payload)]))
    async with get_session() as db:
        rows = (await db.scalars(select(ChatHistory).where(ChatHistory.session_id == group))).all()
    assert len(rows) == 1
    assert rows[0].content_type == "text"
    assert "卡片标题" in rows[0].content
    assert "短摘要" in rows[0].content
    assert "https://" not in rows[0].content
    assert queued.await_count == int(addressed)
    assert not images


async def test_inbound_stores_native_order_and_keeps_legacy_history(deliver_message, monkeypatch):
    from uuid import uuid4

    from sqlalchemy import select
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage
    from nonebot.adapters.onebot.v11 import Message, MessageSegment

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import ChatHistory, StructuredMessage

    deliver, _, _ = deliver_message
    group = f"structured-inbound-{uuid4()}"
    monkeypatch.setattr(plugin.plugin_config, "message_refactor_pilot_groups", [group])
    native = Message([MessageSegment.text("帮"), MessageSegment.at("123"),
                      MessageSegment.text("看"), MessageSegment.image("https://example.test/a.png"),
                      MessageSegment.text("这个")])
    unified = UniMessage.text("帮").at("123").text("看").image(raw=b"not-downloaded").text("这个")
    await deliver(group, "id-1", "帮看这个", message=unified, original_message=native)
    other_group = group + "-other"
    await deliver(other_group, "id-2", "非试运行群")
    async with get_session() as db:
        row = await db.scalar(select(StructuredMessage).where(StructuredMessage.session_id == group))
        legacy = (await db.scalars(select(ChatHistory).where(ChatHistory.session_id == group))).all()
        assert await db.scalar(select(StructuredMessage).where(StructuredMessage.session_id == other_group)) is None
        assert row is not None
        assert [part["type"] for part in row.parts] == ["text", "mention", "text", "image", "text"]
        assert row.parts[1]["target"] == "123"
        assert row.sender_id == "member-1"
        assert len(legacy) == 1
        assert "id: id-1" in legacy[0].content


async def test_real_inbound_burst_commits_both_messages_before_one_queue_admission(deliver_message, monkeypatch):
    from uuid import uuid4

    from sqlalchemy import select
    from nonebot_plugin_orm import get_session

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import ChatHistory
    from nonebot_plugin_ai_groupmate.message_batching import InputBatcher

    deliver, _, _ = deliver_message
    now = [0.0]
    batcher = InputBatcher(clock=lambda: now[0])
    monkeypatch.setattr(plugin, "_input_batcher", batcher)
    monkeypatch.setattr(plugin.plugin_config, "group_message_debounce_seconds", 0.5)
    group = f"batched-inbound-{uuid4()}"
    captured = []

    async def queue(_group, request):
        async with get_session() as db:
            rows = (await db.scalars(select(ChatHistory).where(ChatHistory.session_id == group))).all()
            assert len(rows) == 2
        captured.append(request)
        return True
    monkeypatch.setattr(plugin, "_queue_group_reply_request", queue)
    try:
        await deliver(group, "10001", "这个是什么厂的", addressed=True)
        await deliver(group, "10002", "我说右边那个")
        now[0] = 2.0
        for pending in batcher.pending.values():
            pending.changed.set()
        await asyncio.gather(*list(batcher.tasks))
        assert len(captured) == 1
        assert captured[0].is_tome
        assert captured[0].input_batch == (("10001", "这个是什么厂的"), ("10002", "我说右边那个"))
    finally:
        await batcher.close()


async def test_inbound_stop_cancels_waiting_burst(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.message_batching import InputBatcher

    deliver, queued, _ = deliver_message
    now = [0.0]
    batcher = InputBatcher(clock=lambda: now[0])
    monkeypatch.setattr(plugin, "_input_batcher", batcher)
    monkeypatch.setattr(plugin.plugin_config, "group_message_debounce_seconds", 0.5)
    try:
        await deliver("batch-stop", "10001", "说点什么", addressed=True)
        await deliver("batch-stop", "10002", "别插话")
        await asyncio.gather(*list(batcher.tasks))
        queued.assert_not_awaited()
    finally:
        await batcher.close()


@pytest.fixture
def deliver_message(monkeypatch):
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_uninfo import SceneType
    from nonebot_plugin_alconna import UniMessage

    import nonebot_plugin_ai_groupmate as plugin

    queued = AsyncMock(return_value=True)
    images = []
    monkeypatch.setattr(plugin, "get_bots", lambda: {"bot-1": None, "bot-2": None})
    monkeypatch.setattr(plugin, "_queue_group_reply_request", queued)
    monkeypatch.setattr(plugin, "_schedule_rag_vectorization", lambda *_: None)
    monkeypatch.setattr(plugin, "note_group_activity", lambda *_, **__: None)
    monkeypatch.setattr(plugin, "_load_repeat_chain_text", AsyncMock(return_value=None))
    monkeypatch.setattr(plugin, "_sample_proactive_reply_modes", lambda **_: (False, False, False))
    monkeypatch.setattr(plugin, "is_onebot_context", lambda *_: False)
    monkeypatch.setattr(plugin, "_start_background_image_task", lambda *args, **kwargs: images.append(args))
    monkeypatch.setattr(plugin.plugin_config, "bot_name", "咕咕")
    monkeypatch.setattr(plugin.plugin_config, "continuous_conversation_minutes", 5)
    # These tests assert admission policy; burst collection has separate coverage.
    monkeypatch.setattr(plugin.plugin_config, "group_message_debounce_seconds", 0)
    plugin._continuous_conversation_until.clear()
    plugin._explicit_conversation_until.clear()
    plugin.participation.states.clear()
    plugin._observation_schedule.clear()


    async def deliver(
        session_id,
        message_id,
        text,
        *,
        bot_id="bot-1",
        user_id="member-1",
        user_name=None,
        member_nick=None,
        addressed=False,
        message=None,
        message_seq=None,
        original_message=None,
        reply=None,
        is_private=False,
    ):
        monkeypatch.setattr(plugin, "get_message_id", lambda: message_id)
        event = SimpleNamespace(
            message_seq=message_seq,
            original_message=original_message or [],
            reply=reply,
            get_plaintext=lambda: text,
            is_tome=lambda: addressed,
        )
        session = SimpleNamespace(
            scene=SimpleNamespace(id=session_id, type=SceneType.PRIVATE if is_private else SceneType.GROUP),
            user=SimpleNamespace(id=user_id, name=user_name if user_name is not None else user_id, nick=None),
            member=SimpleNamespace(nick=member_nick) if member_nick is not None else None,
            self_id=bot_id,
        )
        async with get_session() as db:
            await plugin.handle_message(
                db,
                message if message is not None else UniMessage.text(text),
                session,
                event,
                SimpleNamespace(self_id=bot_id),
                {},
                SimpleNamespace(get_members=AsyncMock(return_value=[])),
            )

    yield deliver, queued, images
    plugin._continuous_conversation_until.clear()
    plugin._explicit_conversation_until.clear()
    plugin.participation.states.clear()
    plugin._observation_schedule.clear()


async def test_delayed_group_copy_only_enqueues_once_after_history_commit(deliver_message, monkeypatch):
    from uuid import uuid4

    from sqlalchemy import update
    from nonebot_plugin_orm import get_session

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import ChatHistory

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True)
    deliver, queued, _ = deliver_message
    group = f"slow-copy-{uuid4()}"
    await deliver(group, "-71", "说说看", addressed=True)
    # The second account can receive the same ID well after the old 3s window.
    async with get_session() as db:
        await db.execute(update(ChatHistory).where(ChatHistory.session_id == group).values(
            created_at=datetime.datetime.now() - datetime.timedelta(seconds=7.845),
        ))
        await db.commit()
    # Simulate losing the in-process receipts on restart.
    monkeypatch.setattr(plugin, "_group_deliveries", plugin.RecentGroupDeliveries())
    await deliver(group, "-71", "说说看", addressed=True, bot_id="bot-2")
    await deliver(group, "-72", "说说看", addressed=True, bot_id="bot-2")
    assert [call.args[1].message_id for call in queued.await_args_list] == ["-71", "-72"]


async def test_balanced_group_sequence_is_shared_across_receivers_but_not_rooms(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True)
    deliver, queued, _ = deliver_message
    await deliver("sequence-a", "71", "来试试", addressed=True, message_seq=301)
    await deliver("sequence-a", "81", "来试试", addressed=True, message_seq="301", bot_id="bot-2")
    await deliver("sequence-a", "82", "来试试", addressed=True, message_seq=302, bot_id="bot-2")
    await deliver("sequence-b", "81", "来试试", addressed=True, message_seq=301, bot_id="bot-2")
    assert [(call.args[0], call.args[1].message_id) for call in queued.await_args_list] == [
        ("sequence-a", "71"), ("sequence-a", "82"), ("sequence-b", "81"),
    ]


async def test_different_group_sequences_win_over_account_local_id_collision(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True)
    deliver, queued, _ = deliver_message
    await deliver("local-ids", "71", "第一句", addressed=True, message_seq=303)
    await deliver("local-ids", "71", "第二句", addressed=True, message_seq=304, bot_id="bot-2")
    assert queued.await_count == 2


async def test_valid_sequences_keep_repeated_text_with_placeholder_ids(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True)
    deliver, queued, _ = deliver_message
    await deliver("sequenced", "0", "在吗", addressed=True, message_seq=20)
    await deliver("sequenced", "0", "在吗", addressed=True, message_seq=20, bot_id="bot-2")
    await deliver("sequenced", "0", "在吗", addressed=True, message_seq=21)
    assert queued.await_count == 2


async def test_balanced_copies_with_no_ids_do_not_mix_unrelated_questions(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True)
    deliver, queued, _ = deliver_message
    await deliver("unidentified", "unknown", "第一句", addressed=True, message_seq=0)
    await deliver("unidentified", "unknown", "第一句", addressed=True, bot_id="bot-2")
    await deliver("unidentified", "unknown", "第二句", addressed=True, message_seq=-1)
    assert [call.args[1].input_batch[0][1] for call in queued.await_args_list] == ["第一句", "第二句"]


@pytest.mark.parametrize(("first_seq", "second_seq"), [(50, None), (None, 50), (50, 50)])
async def test_balanced_image_only_copies_start_one_download(deliver_message, monkeypatch, first_seq, second_seq):
    from nonebot_plugin_alconna import UniMessage

    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True)
    deliver, queued, images = deliver_message
    group = f"image-copy-{first_seq}-{second_seq}"
    await asyncio.gather(
        deliver(group, "-701", "", message=UniMessage.image(raw=b"offline"), message_seq=first_seq),
        deliver(group, "-701", "", message=UniMessage.image(raw=b"offline"), message_seq=second_seq, bot_id="bot-2"),
    )
    assert len(images) == 1
    queued.assert_not_awaited()


async def test_explicit_target_owns_group_message_even_when_other_account_arrives_first(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True)
    deliver, queued, _ = deliver_message
    mention = [SimpleNamespace(type="at", data={"qq": "bot-2"})]
    for account in ("bot-1", "bot-2", "bot-2"):
        await deliver("target-owner", "101", "来看看", message_seq=99, original_message=mention, bot_id=account)
    queued.assert_awaited_once()
    assert queued.await_args is not None
    assert queued.await_args.args[1].bot.self_id == "bot-2"


@pytest.mark.asyncio
@pytest.mark.parametrize("continues", [False, True])
async def test_unquoted_response_to_proactive_turn_requires_real_continuation(deliver_message, monkeypatch, continues):
    from nonebot_plugin_orm import get_session

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import ChatHistory
    from nonebot_plugin_ai_groupmate.agent.feedback import record_post, recent_feedback

    deliver, queued, _ = deliver_message
    group = f"open-topic-{continues}"
    key = ("bot-1", group)
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda _: 0.01)
    monkeypatch.setattr(plugin.plugin_config, "global_model_daily_group_limit_enabled", False)
    async with get_session() as db:
        db.add(ChatHistory(session_id=group, user_id="bot-1", user_name="咕咕", content_type="bot", content="还有人想换个方向试试吗"))
        await db.commit()
    plugin.participation.sent(key, proactive=True)
    await record_post(key, "unknown", "20000", "还有人想换个方向试试吗", now=plugin.utcnow())
    await deliver(group, "20001", "我可以试下", user_id="member-3")
    queued.assert_awaited_once()

    async def decide(*args, **kwargs):
        if continues:
            kwargs["on_continuation"]()
        return True  # Eligible group banter alone may not bypass the cooldown.

    agent = AsyncMock(return_value=SimpleNamespace(need_reply=False, text=None))
    monkeypatch.setattr(plugin, "check_if_should_reply", decide)
    monkeypatch.setattr(plugin, "choice_response_strategy", agent)
    await plugin.handle_reply_request(queued.await_args.args[1])
    assert agent.await_count == int(continues)
    seen, = await recent_feedback(key, "unknown")
    assert seen.outcome == ("continued" if continues else "unknown")
    for i in range(4):
        await deliver(group, str(20100 + i), "其他发言", user_id=f"member-{i + 5}")
    assert queued.await_count <= 3


async def test_stop_after_interjecting_outlasts_the_short_chat_window(deliver_message, monkeypatch):
    from uuid import uuid4

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.agent.feedback import record_post, recent_feedback

    deliver, queued, _ = deliver_message
    group = uuid4().hex
    key = ("bot-1", group)
    monkeypatch.setattr(plugin.plugin_config, "initiative_enabled", True)
    plugin.participation.sent(key, proactive=True)
    now = plugin.utcnow()
    await record_post(key, "unknown", "30000", "我想试试新办法", now=now)
    await deliver(group, "30001", "别插话", addressed=True)
    queued.assert_not_awaited()
    plugin.participation.states.clear()
    history = await recent_feedback(key, "unknown", now=now + datetime.timedelta(hours=13))
    assert [item.outcome for item in history] == ["stopped"]
    assert not await recent_feedback(key, "unknown", now=now + datetime.timedelta(days=8))


@pytest.mark.asyncio
async def test_continuation_survives_bot_switch_for_same_user(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True, raising=False)
    deliver, queued, _ = deliver_message
    await deliver("continuation-switch", "1", "接下来我们连续聊天", addressed=True, bot_id="bot-1")
    queued.reset_mock()
    await deliver("continuation-switch", "2", "2+2=", bot_id="bot-2")
    queued.assert_awaited_once()


@pytest.mark.asyncio
async def test_balanced_continuation_is_shared_in_one_room_and_exit_clears_it(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True)
    deliver, queued, _ = deliver_message
    await deliver("balanced-scope", "1", "你好", addressed=True, bot_id="bot-1")
    queued.reset_mock()
    await deliver("balanced-scope", "2", "2+2=", bot_id="bot-2", user_id="another-user")
    queued.assert_awaited_once()
    assert queued.await_args.args[1].user_id == "another-user"
    assert queued.await_args.args[1].is_continuous
    queued.reset_mock()
    await deliver("another-group", "3", "2+2=", bot_id="bot-2")
    queued.assert_not_awaited()
    await deliver("balanced-scope", "4", "别插话", bot_id="bot-2")
    await deliver("balanced-scope", "5", "继续刚才的话", bot_id="bot-1")
    queued.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "sender"), [
    ("/help", "member-1"),
    ("你好", "bot-2"),
    ("你好", "external-bot"),
])
async def test_commands_and_bots_do_not_start_a_room_conversation(deliver_message, monkeypatch, text, sender):
    import nonebot_plugin_ai_groupmate as plugin

    deliver, queued, _ = deliver_message
    monkeypatch.setattr(plugin.plugin_config, "initiative_bot_ids", ["external-bot"])
    group = f"ignored-opener-{sender}"
    await deliver(group, "101", text, addressed=True, user_id=sender)
    queued.reset_mock()
    await deliver(group, "102", "现在轮到谁了", user_id="member-2")
    queued.assert_not_awaited()


@pytest.mark.asyncio
async def test_explicit_conversation_mode_follows_pooled_bot_and_ends_on_request(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    monkeypatch.setattr(plugin, "_shared_balancer_enabled", lambda: True)
    deliver, _, _ = deliver_message
    await deliver("explicit-pool", "1", "接下来我们连续聊天", addressed=True, bot_id="bot-1")
    assert plugin._is_explicit_conversation("explicit-pool", "member-1", "bot-2")
    assert not plugin._is_explicit_conversation("explicit-pool", "other", "bot-2")
    await deliver("explicit-pool", "2", "别插话", bot_id="bot-2")
    assert not plugin._is_explicit_conversation("explicit-pool", "member-1", "bot-1")


@pytest.mark.parametrize("enabled", [True, False])
async def test_jargon_learning_observes_silent_group_text_but_not_private_bots_or_duplicates(deliver_message, monkeypatch, tmp_path, enabled):
    from uuid import uuid4
    from unittest.mock import Mock

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.agent import jargon_learning

    schedule = Mock(return_value=True)
    monkeypatch.setattr(jargon_learning, "schedule_jargon_learning", schedule)
    monkeypatch.setattr(plugin, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(plugin.plugin_config, "group_jargon_learning_enabled", enabled)
    monkeypatch.setattr(plugin.plugin_config, "chat_api_key", "test-only")
    deliver, queued, _ = deliver_message
    group = f"jargon-{uuid4()}"
    await deliver(group, "term-1", "蓝票又没了")
    await deliver(group, "term-1", "蓝票又没了")
    await deliver(f"private-{uuid4()}", "private", "蓝票是什么", is_private=True)
    await deliver(group, "bot-msg", "蓝票是错的", user_id="bot-2")
    assert schedule.call_count == int(enabled)
    queued.assert_not_awaited()
    if enabled:
        assert schedule.call_args.args[:2] == (tmp_path / "group_jargon", group)
        assert set(schedule.call_args.kwargs["excluded_users"]) == {"bot-1", "bot-2"}
        assert schedule.call_args.args[2] is plugin.get_jargon_discovery_model
        assert schedule.call_args.kwargs["review_model_factory"] is plugin.get_jargon_review_model


@pytest.mark.asyncio
async def test_only_new_group_text_feeds_affinity_with_public_api(deliver_message, monkeypatch):
    from uuid import uuid4
    from unittest.mock import Mock

    import nonebot_plugin_ai_groupmate as plugin

    deliver, _, _ = deliver_message
    note = Mock()
    monkeypatch.setattr(plugin, "note_group_activity", note)
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda *_: 0.01)
    group = f"affinity-inbound-{uuid4()}"
    await deliver(group, "new", "最近有首歌很好听")
    await deliver(group, "new", "最近有首歌很好听")
    await deliver(group, "command", "/查看群API")
    await deliver(f"private-{uuid4()}", "private", "聊聊天", is_private=True)
    note.assert_called_once_with(("bot-1", group), interaction=False)
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda *_: 0)
    await deliver(group, "disabled", "另一个话题")
    assert note.call_count == 1


@pytest.mark.asyncio
async def test_ordinary_chat_is_counted_locally_and_only_due_looks_are_queued(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.observation import MIN_NEW_MESSAGES, ObservationSchedule

    deliver, queued, _ = deliver_message
    now = [1000.0]
    observer = ObservationSchedule(lambda: now[0], lambda: 2700)
    monkeypatch.setattr(plugin, "_observation_schedule", observer)
    monkeypatch.setattr(plugin.plugin_config, "proactive_observation_enabled", True)
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda *_: 0.01)
    gatekeeper, agent = AsyncMock(), AsyncMock()
    monkeypatch.setattr(plugin, "check_if_should_reply", gatekeeper)
    monkeypatch.setattr(plugin, "choice_response_strategy", agent)
    for number in range(12):
        await deliver("observation-inbound", str(number), f"最近听的第{number}首歌")
    await deliver("observation-inbound", "11", "最近听的第11首歌")  # Duplicate.
    await deliver("observation-inbound", "command", "/查看群API")
    await deliver("observation-private", "private", "私聊不观察", is_private=True)
    queued.reset_mock()  # Private delivery is an addressed request.
    assert observer.watches[("bot-1", "observation-inbound")].messages == MIN_NEW_MESSAGES
    assert len(observer.watches) == 1
    await plugin._occasionally_observe_groups()
    queued.assert_not_awaited()
    gatekeeper.assert_not_awaited()
    agent.assert_not_awaited()
    now[0] += 2700
    await deliver("observation-inbound", "latest", "这个谱面还挺好玩的")
    await plugin._occasionally_observe_groups()
    queued.assert_awaited_once()
    request = queued.await_args.args[1]
    assert request.proactive_observation
    assert not request.is_tome
    assert not request.is_continuous
    assert request.reply_to_id is None
    assert request.repeat_text is None
    queued.reset_mock()
    for _ in range(10):
        await plugin._occasionally_observe_groups()
    queued.assert_not_awaited()
    gatekeeper.assert_not_awaited()
    agent.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("suppressed", ["disabled", "probability_zero", "recent_reply", "recent_check", "disconnected", "stopped"])
async def test_due_observation_respects_live_controls(deliver_message, monkeypatch, suppressed):
    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.observation import ObservationSchedule
    from nonebot_plugin_ai_groupmate.participation import ParticipationPolicy

    deliver, queued, _ = deliver_message
    now = [1000.0]
    observer = ObservationSchedule(lambda: now[0], lambda: 2700)
    monkeypatch.setattr(plugin, "_observation_schedule", observer)
    monkeypatch.setattr(plugin, "participation", ParticipationPolicy(lambda: now[0]))
    monkeypatch.setattr(plugin.plugin_config, "proactive_observation_enabled", True)
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda *_: 0.01)
    for number in range(12):
        await deliver("observation-controls", str(number), f"第{number}条新聊天")
    now[0] += 2700
    await deliver("observation-controls", "latest", "继续这个话题")
    if suppressed == "disabled":
        monkeypatch.setattr(plugin.plugin_config, "proactive_observation_enabled", False)
    elif suppressed == "probability_zero":
        monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda *_: 0)
    elif suppressed == "recent_reply":
        plugin.participation.sent(("bot-1", "observation-controls"), proactive=False)
    elif suppressed == "recent_check":
        plugin.participation.state(("bot-1", "observation-controls")).last_check = now[0]
    elif suppressed == "disconnected":
        monkeypatch.setattr(plugin, "get_bots", lambda: {})
    else:
        await deliver("observation-controls", "stop", "别插话", addressed=True)
    queued.reset_mock()
    await plugin._occasionally_observe_groups()
    queued.assert_not_awaited()


@pytest.mark.asyncio
async def test_observation_uses_only_bounded_recent_text_and_can_be_disabled_inflight(deliver_message, monkeypatch):
    from nonebot.adapters import Bot, Event
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_uninfo import Uninfo, SceneType, QryItrface

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import ChatHistory
    from nonebot_plugin_ai_groupmate.participation import observation_guard, group_delivery_allowed

    session_id = "observation-bounded-context"
    async with get_session() as db:
        for number in range(30):
            db.add(ChatHistory(session_id=session_id, user_id="member-1", user_name="Alice", content_type="text", content=f"第{number}条" + "聊天正文" * 300, created_at=datetime.datetime.now() - datetime.timedelta(seconds=60 - number)))
        db.add(ChatHistory(session_id=session_id, user_id="member-1", user_name="Alice", content_type="image", content="图片不分析"))
        db.add(ChatHistory(session_id="other-group", user_id="member-1", user_name="Alice", content_type="text", content="别的群不读取"))
        await db.commit()
    monkeypatch.setattr(plugin.plugin_config, "proactive_observation_enabled", True)
    monkeypatch.setattr(plugin.plugin_config, "global_model_daily_group_limit_enabled", False)
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda *_: 0.01)
    gatekeeper, history_loader = AsyncMock(return_value=True), AsyncMock()
    monkeypatch.setattr(plugin, "check_if_should_reply", gatekeeper)
    monkeypatch.setattr(plugin, "_load_agent_history", history_loader)

    async def choose(db, group, request_id, history, *args, **kwargs):
        assert len(history) == 20
        assert all(row.session_id == session_id and row.content_type == "text" and len(row.content) <= 600 for row in history)
        assert kwargs["proactive_observation"] is True
        assert group_delivery_allowed(session_id)
        monkeypatch.setattr(plugin.plugin_config, "proactive_observation_enabled", False)
        assert not group_delivery_allowed(session_id)
        return SimpleNamespace(need_reply=False, text=None)

    agent = AsyncMock(side_effect=choose)
    monkeypatch.setattr(plugin, "choice_response_strategy", agent)
    await plugin.handle_reply_logic(
        "observation-test", cast(Uninfo, SimpleNamespace(scene=SimpleNamespace(id=session_id, type=SceneType.GROUP), self_id="bot-1")),
        cast(QryItrface, SimpleNamespace(get_members=AsyncMock(return_value=[]))), cast(Bot, SimpleNamespace(self_id="bot-1")),
        cast(Event, SimpleNamespace()), "咕咕", "member-1", "Alice", False, False, None, proactive_observation=True,
    )
    agent.assert_awaited_once()
    gatekeeper.assert_awaited_once()
    assert '"candidate_reason": "observation"' in gatekeeper.call_args.kwargs["turn_context"]
    history_loader.assert_not_awaited()
    assert observation_guard.get() is None
    assert plugin.delivery_context.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_name", "member_nick", "text"),
    [
        ("\n\t\n\x07$ÿĀ\x11\x10\n\x06\x12\x04\n\t\n\x07$ÿĀ\x11\x10\x10\x00", None, "太像那谁"),
        ("Alice", "群\x00昵称", "太像那谁"),
        ("Alice", None, "太\x00像那谁\x00\n下一行\t🙂"),
        ("中文昵称🙂", None, "太像那谁\n下一行\t🙂"),
    ],
)
async def test_inbound_text_strips_nul_before_database_write(deliver_message, user_name, member_nick, text):
    from uuid import uuid4

    from sqlalchemy import Select, event
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import ChatHistory

    # SQLite accepts NUL, so enforce PostgreSQL's restriction at the SQL boundary.
    def reject_nul(_conn, _cursor, statement, parameters, _context, _executemany):
        if statement.startswith("INSERT INTO nonebot_plugin_ai_groupmate_chathistory"):
            if any(isinstance(value, str) and "\x00" in value for value in parameters):
                raise ValueError('invalid byte sequence for encoding "UTF8": 0x00')

    deliver, _, _ = deliver_message
    session_id = f"inbound-nul-{uuid4()}"
    async with get_session() as db:
        engine = db.get_bind()
        event.listen(engine, "before_cursor_execute", reject_nul)
        try:
            await deliver(session_id, "-2072206098", text, user_name=user_name, member_nick=member_nick)
            # Different transport IDs remain separate even if their bodies match.
            await deliver(session_id, "-2072206097", text, user_name=user_name, member_nick=member_nick, bot_id="bot-2")
            rows = (await db.execute(Select(ChatHistory).where(ChatHistory.session_id == session_id))).scalars().all()
            assert len(rows) == 2
            assert all(row.user_name == (member_nick or user_name).replace("\x00", "") for row in rows)
            assert {row.content for row in rows} == {f"id: {message_id}\n{text.replace(chr(0), '')}" for message_id in ("-2072206098", "-2072206097")}
        finally:
            event.remove(engine, "before_cursor_execute", reject_nul)


@pytest.mark.asyncio
async def test_followup_window_does_not_follow_user_to_another_bot(deliver_message):
    deliver, queued, _ = deliver_message
    await deliver("followup-bot-isolation", "1", "你好", addressed=True)
    queued.reset_mock()

    await deliver("followup-bot-isolation", "2", "接着聊", bot_id="bot-2")

    queued.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["不是和你说话", "我和另一个bot交流呐，别搞混了", "别插话", "ai别讲话", "闭嘴", "你闭嘴", "咕咕闭嘴"])
async def test_explicit_disengagement_clears_followup_without_reply(deliver_message, text):
    deliver, queued, _ = deliver_message
    await deliver(f"followup-exit-{text}", "1", "你好", addressed=True)
    queued.reset_mock()

    await deliver(f"followup-exit-{text}", "2", text, addressed=True)
    await deliver(f"followup-exit-{text}", "3", "继续刚才的话")

    queued.assert_not_awaited()


@pytest.mark.asyncio
async def test_unaccepted_followup_does_not_extend_window(deliver_message):
    import nonebot_plugin_ai_groupmate as plugin

    deliver, queued, _ = deliver_message
    await deliver("followup-no-refresh", "1", "你好", addressed=True)
    original = dict(plugin._continuous_conversation_until)
    queued.reset_mock()

    await deliver("followup-no-refresh", "2", "嗯")

    assert plugin._continuous_conversation_until == original


@pytest.mark.asyncio
@pytest.mark.parametrize("image_only", [False, True])
async def test_outbound_echo_is_deduplicated_across_sender_and_content_type(deliver_message, image_only):
    from sqlalchemy import Select
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate.model import ChatHistory

    deliver, queued, images = deliver_message
    session_id = f"outbound-echo-{image_only}"
    async with get_session() as db:
        db.add(ChatHistory(
            session_id=session_id,
            user_id="咕咕",
            user_name="咕咕",
            content_type="bot",
            content="id: 468370284\n发送了图片" if image_only else "id: 468370284\n我也觉得",
            created_at=datetime.datetime.now() - datetime.timedelta(seconds=20),
        ))
        await db.commit()

    await deliver(
        session_id,
        "468370284",
        "" if image_only else "我也觉得",
        user_id="another-process-bot-account",
        message=UniMessage.image(raw=b"not-downloaded") if image_only else None,
    )

    async with get_session() as db:
        rows = (await db.execute(Select(ChatHistory).where(ChatHistory.session_id == session_id))).scalars().all()
        assert len(rows) == 1
        assert rows[0].content_type == "bot"
    queued.assert_not_awaited()
    assert images == []


@pytest.mark.asyncio
async def test_other_bot_can_still_address_current_bot(deliver_message):
    deliver, queued, _ = deliver_message

    await deliver("other-bot-participation", "fresh-message", "一起聊聊", user_id="another-process-bot-account", addressed=True)

    queued.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", ["at", "reply"])
async def test_explicit_route_to_other_connected_bot_stays_ignored(deliver_message, reference):
    deliver, queued, _ = deliver_message

    await deliver(
        f"other-bot-route-{reference}",
        "1",
        "你好",
        addressed=True,
        original_message=[SimpleNamespace(type="at", data={"qq": "bot-2"})] if reference == "at" else None,
        reply=SimpleNamespace(sender=SimpleNamespace(user_id="bot-2"), id="42") if reference == "reply" else None,
    )

    queued.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["他说‘别插话’，你觉得呢", "你怎么又来插话哈哈", "不要沉默，继续说", "他说‘闭嘴’，你觉得呢", "闭嘴哈哈，我开玩笑的"])
async def test_quoted_or_playful_words_do_not_disengage(deliver_message, text):
    deliver, queued, _ = deliver_message
    await deliver(f"followup-not-an-exit-{text}", "1", text, addressed=True)

    queued.assert_awaited_once()


@pytest.mark.asyncio
async def test_stop_command_to_someone_else_does_not_clear_our_followup(deliver_message):
    from nonebot_plugin_alconna import UniMessage

    deliver, queued, _ = deliver_message
    await deliver("followup-other-target", "1", "你好", addressed=True)
    queued.reset_mock()
    await deliver("followup-other-target", "2", "别插话", message=UniMessage.at("other-member").text("别插话"))
    queued.assert_not_awaited()

    await deliver("followup-other-target", "3", "继续我们的聊天")

    queued.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_text", ["别插话", "咕咕闭嘴"])
async def test_explicit_readdressing_restores_conversation_after_disengagement(deliver_message, stop_text):
    deliver, queued, _ = deliver_message
    session_id = f"followup-restart-{stop_text}"
    await deliver(session_id, "1", "你好", addressed=True)
    await deliver(session_id, "2", stop_text)
    queued.reset_mock()

    await deliver(session_id, "3", "回来聊一下", addressed=True)
    await deliver(session_id, "4", "继续")

    assert queued.await_count == 2


@pytest.mark.asyncio
async def test_human_text_record_does_not_hide_image_component_of_same_message(deliver_message):
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate.model import ChatHistory

    deliver, queued, images = deliver_message
    async with get_session() as db:
        db.add(ChatHistory(session_id="human-image-part", user_id="member-1", user_name="Alice", content_type="text", content="id: 42\n看这张图"))
        await db.commit()

    await deliver("human-image-part", "42", "", message=UniMessage.image(raw=b"not-downloaded"))

    assert len(images) == 1
    queued.assert_not_awaited()


@pytest.mark.asyncio
async def test_placeholder_platform_id_is_not_used_as_echo_evidence(deliver_message):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import ChatHistory

    deliver, queued, _ = deliver_message
    async with get_session() as db:
        db.add(ChatHistory(session_id="unknown-id", user_id="咕咕", user_name="咕咕", content_type="bot", content="id: unknown\n之前的回复"))
        await db.commit()

    await deliver("unknown-id", "unknown", "新问题", addressed=True)

    queued.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("accepted", "disengaged_while_waiting"), [(False, False), (True, False), (True, True)])
async def test_followup_refresh_requires_gatekeeper_acceptance(deliver_message, monkeypatch, accepted, disengaged_while_waiting):
    from nonebot.adapters import Bot, Event
    from nonebot_plugin_uninfo import Uninfo, SceneType, QryItrface

    import nonebot_plugin_ai_groupmate as plugin

    deliver, _, _ = deliver_message
    session_id = f"followup-gate-{accepted}-{disengaged_while_waiting}"
    await deliver(session_id, "1", "你好", addressed=True)
    original = dict(plugin._continuous_conversation_until)
    async def check_gatekeeper(*args, **kwargs):
        if disengaged_while_waiting:
            await deliver(session_id, "2", "不是和你说话", addressed=True)
        return accepted

    gatekeeper = AsyncMock(side_effect=check_gatekeeper)
    agent = AsyncMock(return_value=SimpleNamespace(need_reply=False, text=None))
    monkeypatch.setattr(plugin, "check_if_should_reply", gatekeeper)
    monkeypatch.setattr(plugin, "choice_response_strategy", agent)
    monkeypatch.setattr(plugin.plugin_config, "global_model_daily_group_limit_enabled", False)
    monkeypatch.setattr(plugin.plugin_config, "global_model_daily_private_user_limit_enabled", False)
    await plugin.handle_reply_logic(
        "test-request",
        cast(Uninfo, SimpleNamespace(scene=SimpleNamespace(id=session_id, type=SceneType.GROUP), self_id="bot-1")),
        cast(QryItrface, SimpleNamespace(get_members=AsyncMock(return_value=[]))),
        cast(Bot, SimpleNamespace(self_id="bot-1")),
        cast(Event, SimpleNamespace()),
        "咕咕",
        "member-1",
        "Alice",
        False,
        True,
        None,
    )

    gatekeeper.assert_awaited_once()
    if disengaged_while_waiting:
        assert plugin._continuous_conversation_until == {}
        agent.assert_not_awaited()
    elif accepted:
        assert plugin._continuous_conversation_until != original
        agent.assert_awaited_once()
    else:
        assert plugin._continuous_conversation_until == original
        agent.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_while_judging", [False, True])
async def test_adaptive_reply_sees_bot_history_and_rechecks_stop(deliver_message, monkeypatch, stop_while_judging):
    from nonebot.adapters import Bot, Event
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_uninfo import Uninfo, SceneType, QryItrface

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import ChatHistory

    deliver, _, _ = deliver_message
    session_id = f"adaptive-history-{stop_while_judging}"
    key = ("bot-1", session_id)
    async with get_session() as db:
        db.add(ChatHistory(session_id=session_id, user_id="bot-1", user_name="咕咕", content_type="bot", content="先把大任务拆成三个步骤。"))
        await db.commit()
    await deliver(session_id, "1", "你刚才说的三个步骤怎么分？", user_id="member-2")
    captured = []

    async def gatekeeper(history, current, *args, **kwargs):
        captured.append(history)
        assert "[Bot]" in history
        assert "先把大任务拆成三个步骤" in history
        assert "member-2" in history
        assert "三个步骤怎么分" in current
        assert kwargs["participation_context"]
        assert "affinity_review" not in kwargs
        if stop_while_judging:
            plugin.participation.observe(key, addressed=False, disengaged=True)
        kwargs["on_continuation"]()
        return True

    agent = AsyncMock(return_value=SimpleNamespace(need_reply=False, text=None))
    monkeypatch.setattr(plugin, "check_if_should_reply", gatekeeper)
    monkeypatch.setattr(plugin, "choice_response_strategy", agent)
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda _: 0.01)
    monkeypatch.setattr(plugin.plugin_config, "global_model_daily_group_limit_enabled", False)
    await plugin.handle_reply_logic(
        "adaptive-request",
        cast(Uninfo, SimpleNamespace(scene=SimpleNamespace(id=session_id, type=SceneType.GROUP), self_id="bot-1")),
        cast(QryItrface, SimpleNamespace(get_members=AsyncMock(return_value=[]))),
        cast(Bot, SimpleNamespace(self_id="bot-1")),
        cast(Event, SimpleNamespace()),
        "咕咕", "member-2", "Bob", False, False, None,
    )
    assert len(captured) == 1
    assert agent.await_count == int(not stop_while_judging)
    assert plugin.delivery_context.get() is None


@pytest.mark.asyncio
async def test_old_bot_id_outside_echo_window_does_not_hide_new_input(deliver_message):
    from sqlalchemy import Select
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import ChatHistory

    deliver, queued, _ = deliver_message
    async with get_session() as db:
        db.add(ChatHistory(
            session_id="old-platform-id",
            user_id="咕咕",
            user_name="咕咕",
            content_type="bot",
            content="id: 42\n旧的回复",
            created_at=datetime.datetime.now() - datetime.timedelta(hours=2),
        ))
        await db.commit()

    await deliver("old-platform-id", "42", "新问题", addressed=True)

    queued.assert_awaited_once()
    async with get_session() as db:
        rows = (await db.execute(Select(ChatHistory).where(ChatHistory.session_id == "old-platform-id"))).scalars().all()
        assert len(rows) == 2
        assert rows[-1].content_type == "text"


@pytest.mark.asyncio
async def test_inbound_handler_only_records_opted_in_human_message(deliver_message, monkeypatch):
    from uuid import uuid4

    from sqlalchemy import select
    from nonebot_plugin_orm import get_session

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import BrainObservationMessage

    group, peer, other = uuid4().hex, uuid4().hex, uuid4().hex
    monkeypatch.setattr(plugin.plugin_config, "cross_group_spaces", {"test": [group, peer]})
    monkeypatch.setattr(plugin, "adapter_name", lambda _bot: "test-platform")
    deliver, _, _ = deliver_message
    await deliver(group, "source-1", "周末有活动", user_id="alice")
    await deliver(group, "source-1", "周末有活动", user_id="alice")
    await deliver(other, "source-2", "普通群消息", user_id="bob")
    async with get_session() as db:
        rows = list((await db.scalars(select(BrainObservationMessage).where(
            BrainObservationMessage.platform == "test-platform",
            BrainObservationMessage.scene_id.in_([group, other]),
        ))).all())
        assert len(rows) == 1
        assert rows[0].scene_id == group
        assert rows[0].text == "周末有活动"


async def test_chat_note_cannot_bypass_normal_group_admission(deliver_message, monkeypatch):
    from uuid import uuid4
    from datetime import datetime

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import ChatHistorySchema
    from nonebot_plugin_ai_groupmate.agent.initiative import prepare_initiative

    group = uuid4().hex
    monkeypatch.setattr(plugin, "resolve_group_reply_probability", lambda _: .01)
    source = ChatHistorySchema(msg_id=26, user_id="member-1", user_name="群友", session_id=group,
                               content="前面的想法", content_type="text", created_at=datetime.now())
    note, _ = await prepare_initiative("bot-1", group, [source], bot_name="群友甲", request_id=None)
    await note.on_complete({"kind": "wish", "title": "木刻板", "thought": "我想知道新进度", "sources": [26]})
    deliver, queued, _ = deliver_message
    await deliver(group, "5302", "这块木刻板的纹理不一样")
    await plugin._occasionally_observe_groups()
    queued.assert_not_awaited()


async def test_unambiguous_decline_cancels_only_the_speakers_active_invitation(deliver_message, monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin

    deliver, queued, _ = deliver_message
    cancel = AsyncMock(return_value=True)
    monkeypatch.setattr(plugin, "cancel_invitations", cancel)
    await deliver("decline-friend", "9601", "不用加我好友了", user_id="member-4", addressed=True)
    cancel.assert_awaited_once_with("bot-1", "decline-friend", "member-4")
    queued.assert_not_awaited()
