import json
import asyncio
from uuid import uuid4

import pytest


def tools_for(bot, session, private=False, request=None):
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools

    read, save = create_task_record_tools(bot, session, private, request)

    async def invoke(tool, args):
        return json.loads(await tool.ainvoke(args))

    async def lookup(**args):
        return await invoke(read, args)

    async def store(name, notes, expected_version, **args):
        return await invoke(save, dict(name=name, notes=notes, expected_version=expected_version, **args))

    return lookup, store


async def test_persist_resume_and_archive():
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent.task_records import task_record_context

    session = uuid4().hex
    read, save = tools_for("bot", session)
    assert (await save("排班", "甲值周一", 0))["data"]["version"] == 1
    assert (await save("送货", "乙在东门", 0))["ok"]
    async with get_session() as db:
        context = await task_record_context(db, "bot", session, False)
    assert "排班" in context
    assert "甲值周一" not in context
    # A new graph in the same scene can resume after the original turn is gone.
    read, save = tools_for("bot", session)
    assert (await read(name="排班"))["data"]["notes"] == "甲值周一"
    assert (await save("排班", "甲值周一，已到岗", 1, completed=True))["ok"]
    assert (await read())["data"]["names"] == ["送货"]
    assert (await read(completed=True))["data"]["names"] == ["排班"]
    assert (await read(name="排班"))["data"]["completed"]
    async with get_session() as db:
        context = await task_record_context(db, "bot", session, False)
    assert "排班" in context
    assert "甲值周一" not in context
    assert (await save("排班", "甲值周一，追加周二排班", 2))["ok"]
    assert "排班" in (await read())["data"]["names"]


async def test_isolation_conflicts_and_retries():
    session = uuid4().hex
    read, save = tools_for("bot", session)
    assert (await save("任务", "初稿", 0))["ok"]
    assert (await save("任务", "另一份初稿", 0))["reason_code"] == "task_version_conflict"
    for bot, scene, private in [
        ("bot", session, True),
        ("other", session, False),
        ("bot", "elsewhere", False),
    ]:
        other_read, other_save = tools_for(bot, scene, private)
        assert not (await other_read())["data"]["names"]
        assert (await other_read(name="任务"))["reason_code"] == "task_not_found"
        assert not (await other_save("任务", "覆盖", 1))["ok"]

    assert (await save("任务", "第一份更新", 1))["data"]["version"] == 2
    assert (await save("任务", "第一份更新", 1))["data"]["version"] == 2
    assert (await save("任务", "过期的更新", 1))["reason_code"] == "task_version_conflict"
    assert (await read(name="任务"))["data"]["notes"] == "第一份更新"
    expired_read, expired_save = tools_for("bot", session, request="expired")
    assert (await expired_read(name="任务"))["reason_code"] == "request_expired"
    assert (await expired_save("任务", "修改", 2))["reason_code"] == "request_expired"


async def test_two_workers_cannot_overwrite_each_other(tmp_path, monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from nonebot_plugin_ai_groupmate.agent import task_records
    from nonebot_plugin_ai_groupmate.model import BrainTask, BrainWait, BrainAction, TaskDelivery, AgentTaskRecord, TaskPrivateItem

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path.as_posix()}/tasks.sqlite")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(AgentTaskRecord.__table__.create)
            for table in (BrainTask, BrainWait, BrainAction, TaskDelivery, TaskPrivateItem):
                await conn.run_sync(table.__table__.create)
        monkeypatch.setattr(task_records, "get_session", async_sessionmaker(engine))
        read, save = tools_for("bot", "scene")
        for version in (0, 1):
            writes = await asyncio.gather(save("排班", f"甲-{version}", version), save("排班", f"乙-{version}", version))
            assert sorted(w["reason_code"] for w in writes) == ["task_saved", "task_version_conflict"]
            winner = "甲" if writes[0]["ok"] else "乙"
            record = (await read(name="排班"))["data"]
            assert record["notes"] == f"{winner}-{version}"
            assert record["version"] == version + 1
    finally:
        await engine.dispose()


@pytest.mark.parametrize("delivery_table", [False, True])
def test_task_record_migration(delivery_table):
    from sqlalchemy import inspect, create_engine
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    from nonebot_plugin_ai_groupmate.model import TaskDelivery, AgentTaskRecord
    from nonebot_plugin_ai_groupmate.migrations import e139b2c460af_add_task_delivery, d62e1a9f730b_add_agent_task_record

    engine = create_engine("sqlite://")
    migration = e139b2c460af_add_task_delivery if delivery_table else d62e1a9f730b_add_agent_task_record
    table = TaskDelivery.__table__ if delivery_table else AgentTaskRecord.__table__
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        migration.upgrade()
        schema = inspect(conn)
        expected = set(table.columns.keys())
        if delivery_table:  # Schema before the shared-journal migration.
            expected = expected - {"destination_kind", "relay_id", "sender_bot_id"} | {"state", "message_id"}
        else:
            expected.remove("round_state")
        assert {c["name"] for c in schema.get_columns(table.name)} == expected
        assert schema.get_pk_constraint(table.name)["constrained_columns"] == table.primary_key.columns.keys()
        assert {i["name"] for i in schema.get_indexes(table.name)} == {i.name for i in table.indexes}
        if delivery_table:
            assert {tuple(c["column_names"]) for c in schema.get_unique_constraints(table.name)} == {
                ("operation_key",),
                ("bot_id", "recipient", "reply_event"),
            }
        migration.downgrade()
        assert not inspect(conn).has_table(table.name)
    engine.dispose()
