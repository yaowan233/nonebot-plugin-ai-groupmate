from datetime import datetime, timedelta
from unittest.mock import Mock, AsyncMock

from langchain_core.messages import AIMessage, HumanMessage


def evidence(group, n=1, user="p"):
    from nonebot_plugin_ai_groupmate.model import ChatHistorySchema

    return ChatHistorySchema(msg_id=n, session_id=group, user_id=user, user_name="群友",
                             content_type="text", content="这个调式听起来有点凉", created_at=datetime.now())


def idea(**changes):
    return dict({"title": "冷色", "kind": "wish", "thought": "我想知道换掉三度音还会不会有凉意",
                 "sources": [1]}, **changes)


async def prepare(group, history=None, **kwargs):
    from nonebot_plugin_ai_groupmate.agent.initiative import prepare_initiative

    return await prepare_initiative("b", group, history or [evidence(group)], request_id=None, bot_name="小白", **kwargs)


async def test_agent_can_form_a_wish_silently_and_change_its_mind():
    from nonebot_plugin_ai_groupmate.agent.graph import TerminalMetadata, build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.common_tools import finish

    group = "silent-music"
    metadata, prompt = await prepare(group)
    assert "冷色" not in prompt
    feeling = AsyncMock()

    class Model:
        def bind_tools(self, tools):
            props = tools[0]["function"]["parameters"]["properties"]
            assert "initiative" in props
            assert "group_feeling" in props
            return self

        async def ainvoke(self, messages):
            return AIMessage(content="", tool_calls=[{"name": "finish", "args": {
                "initiative": idea(), "group_feeling": {"test": 1}}, "id": "done"}])

    graph = build_chat_graph(Model(), [finish], "test", initiative_metadata=metadata,
                             terminal_metadata=TerminalMetadata("group_feeling", {}, feeling))
    result = await graph.ainvoke({"messages": [HumanMessage(content=prompt)], "session_id": group, "request_id": None})
    assert result["called_finish"] == 1
    feeling.assert_awaited_once_with({"test": 1})
    update, prompt = await prepare(group)
    assert "换掉三度音" in prompt
    assert "换掉三度音" not in (await prepare("elsewhere"))[1]
    await update.on_complete(idea(kind="view", thought="我改主意了，音色更重要"))
    forget, prompt = await prepare(group)
    assert "音色更重要" in prompt
    assert "换掉三度音" not in prompt
    await forget.on_complete({"kind": "drop", "title": "冷色"})
    assert "音色更重要" not in (await prepare(group))[1]


async def test_invalid_or_stale_evidence_cannot_set_a_personal_impression(monkeypatch):
    from sqlalchemy import select
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent import initiative
    from nonebot_plugin_ai_groupmate.model import UserRelation

    group = "record-group"
    archive = Mock()
    monkeypatch.setattr(initiative, "start_group_memory_update", archive)
    history = [evidence(group, 1, "real"), evidence(group, 2, "second"), evidence("foreign", 3)]
    reflection = idea(kind="experience", impression_delta=1, refresh_profile=True)
    for sources in ([3], [42]):
        metadata, _ = await prepare(group, history, speaker="real")
        await metadata.on_complete(dict(reflection, sources=sources))
        assert "冷色" not in (await prepare(group))[1]
    for _ in range(2):
        metadata, _ = await prepare(group, history, speaker="real")
        await metadata.on_complete(dict(reflection, sources=[1, 2]))
    async with get_session() as db:
        relation = (await db.scalars(select(UserRelation).where(UserRelation.user_id == "real"))).one()
        assert relation.favorability == 1
    assert archive.call_count == 1


async def test_wishes_are_passive_and_can_only_be_cancelled_for_the_right_peer():
    from nonebot_plugin_ai_groupmate.agent.initiative import stop_wishes

    key = ("b", "withdrawn")
    metadata, _ = await prepare(key[1], speaker="p")
    await metadata.on_complete(idea())
    await stop_wishes(key, peer="else")
    assert "换掉三度音" in (await prepare(key[1]))[1]
    await stop_wishes(key, peer="p")
    assert "换掉三度音" not in (await prepare(key[1]))[1]


async def test_an_old_tool_call_cannot_reactivate_background_work():
    group = "no-trigger"
    for retired in ({"after_minutes": 15}, {"signals": ["三度音"]}, {"share": "试一下"}, {"next_step": "继续"}):
        metadata, _ = await prepare(group)
        await metadata.on_complete(idea(**retired))
        assert "换掉三度音" not in (await prepare(group))[1]


async def test_promise_is_persisted_before_speaking_and_delivered_once(monkeypatch):
    import json
    from types import SimpleNamespace

    from sqlalchemy import select
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate import scheduled_tasks
    from nonebot_plugin_ai_groupmate.model import ScheduledTask
    from nonebot_plugin_ai_groupmate.agent.reply_tools import create_reply_tool

    group = "promise-case"
    delivered = []

    async def send(message, **kwargs):
        async with get_session() as db:
            row = await db.scalar(select(ScheduledTask).where(ScheduledTask.session_id == group))
            assert row
            assert row.content == "来听这个版本"
            assert row.bot_id == "b"
            delivered.append((row.status, str(message)))
        return SimpleNamespace(msg_ids=[{"message_id": 123}])

    monkeypatch.setattr(UniMessage, "send", send)
    monkeypatch.setattr(plugin, "_observation_enabled", lambda key: True)
    monkeypatch.setattr(scheduled_tasks, "get_bots", lambda: {"b": object()})
    async with get_session() as db:
        reply = create_reply_tool(db, group, bot_name="小白", parse_msg_meta=lambda text: (None, None, text),
                                  promise_bot_id="b", recovery_enabled=False)
        args = {"content": "等会儿发另一个版本", "next_step": "end", "promise_text": "来听这个版本"}
        failed = json.loads(await reply.ainvoke(args))
        assert not failed["ok"]
        assert not delivered
        ok = json.loads(await reply.ainvoke(dict(args, promise_minutes=20)))
        assert ok["ok"]
        job = ok["data"]["promise_job_id"]
    assert delivered == [("preparing", args["content"])]
    now = scheduled_tasks.utcnow() + timedelta(minutes=20)
    monkeypatch.setattr(scheduled_tasks, "utcnow", lambda: now)
    await scheduled_tasks.run_scheduled_task(job)
    await scheduled_tasks.run_scheduled_task(job)
    assert delivered[-1] == ("running", args["promise_text"])
    assert len(delivered) == 2
    async with get_session() as db:
        task = await db.get(ScheduledTask, job)
        assert task is not None
        assert task.status == "completed"


async def test_notes_need_real_chat_sources_and_a_current_revision():
    group = "no-history-left"
    metadata, _ = await prepare(group)
    await metadata.on_complete(idea(sources=[]))
    create, prompt = await prepare(group)
    assert "换掉三度音" not in prompt
    await create.on_complete(idea())
    stale, _ = await prepare(group)
    newer, _ = await prepare(group)
    await newer.on_complete(idea(thought="我想先想想节奏", sources=[]))
    await stale.on_complete(idea(thought="过期的改动", sources=[]))
    assert "先想想节奏" in (await prepare(group))[1]


async def test_self_choice_records_only_confirmed_words_not_invented_experience(monkeypatch):
    from types import SimpleNamespace

    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate import agent

    group = "personal-choice"
    choice = {"kind": "choice", "title": "我的选择", "thought": "编造的经历"}
    invalid, _ = await prepare(group)
    await invalid.on_complete(choice)
    assert "我的选择" not in (await prepare(group))[1]

    class Model:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            return AIMessage(content="", tool_calls=[{"name": "reply_user", "args": {
                "initiative": choice, "content": "我还挺喜欢第二版", "next_step": "end"}, "id": "done"}])

    monkeypatch.setattr(agent, "get_chat_model", Model)
    monkeypatch.setattr(agent, "record_token_usage", AsyncMock())
    monkeypatch.setattr(agent, "build_registered_agent_extensions", AsyncMock(return_value=([], [], [])))
    send = AsyncMock(return_value=SimpleNamespace(msg_ids=[{"message_id": 114514}]))
    monkeypatch.setattr(UniMessage, "send", send)
    async with get_session() as db:
        await agent.choice_response_strategy(db, group, None, [evidence(group)], "p", "用户",
                                             bot_id="b", group_members=[], proactive_observation=True)
    send.assert_awaited_once()
    _, prompt = await prepare(group)
    assert "我还挺喜欢第二版" in prompt
    assert "编造的经历" not in prompt


async def test_failed_commitments_are_visible_for_a_truthful_followup():
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import ScheduledTask
    from nonebot_plugin_ai_groupmate.scheduled_tasks import utcnow

    now, group = utcnow(), "failed-commitment"
    async with get_session() as db:
        db.add(ScheduledTask(job_id="promise-failed", bot_id="b", bot_name="小白", session_id=group,
                             task_type="promise", is_private=False, content="发个结果", status="missed",
                             run_at=now, created_at=now, updated_at=now))
        await db.commit()
    _, context = await prepare(group)
    assert "missed" in context
    assert "发个结果" in context
    assert "发个结果" not in (await prepare("different-group"))[1]


def test_autonomy_migrations_upgrade_and_downgrade():
    import importlib

    from sqlalchemy import inspect, create_engine
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    from nonebot_plugin_ai_groupmate.model import Initiative, InitiativePost, FriendInvitation

    engine = create_engine("sqlite://")
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        migrations = [importlib.import_module("nonebot_plugin_ai_groupmate.migrations." + name)
                      for name in ("601cd5bf7d13_initiative", "bf02ab10ec64_friend_invitation")]
        migrations.extend(importlib.import_module("nonebot_plugin_ai_groupmate.migrations." + name)
                          for name in ("4eab83d17c95_agent_event", "9c32a54bcf71_initiative_progress",
                                       "a81b306952c4_initiative_sharing", "c9c805b6e1d4_hobby_projects",
                                       "93f27e1764bb_interest_feedback", "d268b05b9a76_sharing_and_engagement"))
        for step, migration in enumerate(migrations):
            if step:
                assert migration.down_revision == migrations[step - 1].revision
            migration.upgrade()
        for model in (Initiative, FriendInvitation, InitiativePost):
            table = model.__table__
            assert {c["name"]: c["nullable"] for c in inspect(conn).get_columns(table.name)} == {
                col.name: col.nullable for col in table.columns
            }
            assert {index["name"] for index in inspect(conn).get_indexes(table.name)} == {i.name for i in table.indexes}
        for migration in reversed(migrations):
            migration.downgrade()
        assert not inspect(conn).get_table_names()
    engine.dispose()


async def test_unconfirmed_reply_does_not_leave_a_live_promise(monkeypatch):
    import json
    from types import SimpleNamespace

    from sqlalchemy import select
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate.model import ScheduledTask
    from nonebot_plugin_ai_groupmate.agent.reply_tools import create_reply_tool

    group = "promise-no-receipt"
    monkeypatch.setattr(UniMessage, "send", AsyncMock(return_value=SimpleNamespace(msg_ids=[])))
    async with get_session() as db:
        reply = create_reply_tool(db, group, bot_name="小白", parse_msg_meta=lambda text: (None, None, text),
                                  promise_bot_id="b", recovery_enabled=False)
        result = json.loads(await reply.ainvoke({"content": "我打算晚点发", "next_step": "end",
                                                 "promise_text": "我的版本", "promise_minutes": 20}))
        assert result["delivery_state"] == "unknown"
        task = await db.scalar(select(ScheduledTask).where(ScheduledTask.session_id == group))
        assert task is not None
        assert task.status == "cancelled"
