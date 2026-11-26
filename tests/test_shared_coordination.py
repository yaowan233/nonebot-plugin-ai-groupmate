import json
from uuid import uuid4
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock

import pytest_asyncio


@pytest_asyncio.fixture
async def isolated_sessions(tmp_path, monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from nonebot_plugin_ai_groupmate.agent import task_records, task_delivery
    from nonebot_plugin_ai_groupmate.brain import tools, worker
    from nonebot_plugin_ai_groupmate.model import BrainTask

    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'coordination.db').as_posix()}")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with engine.begin() as db:
            await db.run_sync(BrainTask.metadata.create_all)
        for module in (task_delivery, task_records, tools, worker):
            monkeypatch.setattr(module, "get_session", factory)
        yield factory
    finally:
        await engine.dispose()


async def test_group_and_private_recipients_share_one_task(monkeypatch, isolated_sessions):
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate.model import BrainAction
    from nonebot_plugin_ai_groupmate.brain.tools import create_coordination_tool
    from nonebot_plugin_ai_groupmate.brain.worker import utcnow, run_task, process_candidate
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools
    from nonebot_plugin_ai_groupmate.brain.observations import record_message
    from nonebot_plugin_ai_groupmate.agent.contact_tools import create_contact_tools
    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool
    from nonebot_plugin_ai_groupmate.agent.task_delivery import TaskBinding

    bot = Mock(self_id=uuid4().hex)
    a, b, c = "101", "102", "103"
    spaces = {"活动": [a, b, c]}
    interface = AsyncMock()
    interface.get_members.return_value = [SimpleNamespace(id=uid, name=uid) for uid in ("20", "21")]
    binding = TaskBinding()
    read, save = create_task_record_tools(bot.self_id, a, False, None, binding)
    await save.ainvoke({"name": "集合", "notes": "确认场地和参加时间", "expected_version": 0})

    def coordinator(message_id):
        return create_coordination_tool(
            config=SimpleNamespace(cross_group_spaces=spaces),
            platform="qq",
            bot_id=bot.self_id,
            scene_id=a,
            user_id="host",
            message_id=message_id,
            request_id=None,
            request_text="分别问两个场馆群和两个人的集合时间",
            reachable_groups=AsyncMock(return_value=set(spaces["活动"])),
            binding=binding,
        )

    async def submit(source, target):
        result = json.loads(await coordinator(source).ainvoke({"reason": "集合安排", "target_group_id": target}))
        assert result["ok"], result
        return result["data"]

    primary = await submit("original", b)
    second = await submit("original", c)
    assert primary["task_id"] != second["task_id"]
    retry = await submit("resume", b)
    assert retry["task_id"] == primary["task_id"]
    assert not retry["created"]
    personal = AsyncMock(return_value=SimpleNamespace(msg_ids=["dm"]))
    monkeypatch.setattr(UniMessage, "send", personal)
    async with isolated_sessions() as db:
        dm = create_private_message_tool(
            db, a, None, interface, bot_id=bot.self_id, bot_name="bot", platform="qq", binding=binding
        )
        for user in ("20", "21"):
            receipt = json.loads(
                await dm.ainvoke({"target_user_id": user, "content": "几点到？", "reply_topic": "集合"})
            )
            action = await db.get(BrainAction, receipt["data"]["delivery_id"])
            assert (action.status, action.target_scene, action.receipt_message_id) == ("confirmed", user, "dm")
        await db.commit()
    model = SimpleNamespace(ainvoke=AsyncMock())
    model.ainvoke.return_value = SimpleNamespace(
        content=json.dumps({"kind": "ask", "target_scene": b, "text": "几点集合？"})
    )
    sender = AsyncMock(side_effect=["question", "return"])
    task_id = primary["task_id"]
    assert await run_task(task_id, spaces=spaces, model=model, sender=sender) == "waiting_input"
    async with isolated_sessions() as db:
        for msg, quote in [("unrelated", None), ("explicit", "question")]:
            await record_message(
                db,
                platform="qq",
                bot_id=bot.self_id,
                scene_id=b,
                message_id=msg,
                user_id="organizer",
                text="九点" if quote else "凌晨五点",
                reply_to=quote,
                now=utcnow(),
            )
        await db.commit()
    model.ainvoke.return_value.content = '{"result":"answer"}'
    assert await process_candidate(task_id, spaces=spaces, model=model) == "answer"
    assert await run_task(task_id, spaces=spaces, model=model, sender=sender) == "completed"
    assert sender.await_args is not None
    assert sender.await_args.args[-1] == "original"
    async with isolated_sessions() as db:
        tools = create_contact_tools(
            db,
            "20",
            None,
            "20",
            interface,
            bot,
            "bot",
            is_private=True,
            group_delivery=True,
            friend_requests=False,
            inbound_text="我八点到",
            inbound_id="r1",
            quoted_id="dm",
            platform="qq",
        )
        relay = next(t for t in tools if t.name == "send_group_message")
        assert json.loads(await relay.ainvoke({"group_id": a, "content": "八点到"}))["ok"]
        await db.commit()
    record = json.loads(await read.ainvoke({"name": "集合"}))["data"]
    outcomes = {(x["destination_kind"], x["recipient"]): x for x in record["deliveries"]}
    assert outcomes["private", "20"]["reply_state"] == "answered"
    assert outcomes["private", "21"]["reply_state"] == "waiting"
    assert outcomes["group", c]["state"] == "queued"
    assert outcomes["group", b]["reply_state"] == "answered"
    assert "八点" in record["notes"]
    assert "九点" in record["notes"]
    assert "五点" not in record["notes"]
    assert personal.await_count == 3
    assert sender.await_count == 2
