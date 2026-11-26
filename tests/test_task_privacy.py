import json
from uuid import uuid4

from langchain.tools import tool


async def test_private_assignments_block_public_reply_before_transport_and_allow_selective_showdown():
    from nonebot_plugin_ai_groupmate.agent.task_privacy import TaskAudience, protect_tool
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools

    bot = uuid4().hex
    _, save = create_task_record_tools(bot, "group", False, None)
    items = [{"recipient": "20", "value": "底牌：Qd Jc", "reveal_at_end": True}]
    items += [
        {"recipient": "21", "value": "As", "reveal_at_end": True},
        {"recipient": "20", "value": "白榆-74", "reveal_at_end": False},
    ]

    async def write(version, **kwargs):
        return json.loads(await save.ainvoke(dict(name="协作", notes="阶段记录", expected_version=version, **kwargs)))

    assert (await write(0, private_items=items))["ok"]
    audience = TaskAudience(bot, "group", False)
    sent = []

    @tool
    async def reply_user(content: str) -> str:
        """Capture the outgoing message."""
        sent.append(content)
        return "ok"

    reply = protect_tool(reply_user, audience)
    # Replay the actual public turn from the three-player regression.
    blocked = await reply.ainvoke({"content": "星禾，你手上有Qd Jc，面对大盲2，你怎么选？"})
    assert json.loads(blocked)["reason_code"] == "task_content_private"
    assert "Qd" not in blocked
    assert await audience.check("梅花J 和 Q♦", "group", False)
    assert not sent
    assert await reply.ainvoke({"content": "星禾，轮到你行动。"}) == "ok"
    assert await audience.check("白榆-74", "21", True)
    assert await audience.check("白榆-74", "20", True) is None
    assert await TaskAudience(bot, "20", True).check("白榆-74", "other-group", False)
    assert not (await write(1, reveal_recipients=["20"]))["ok"]
    assert (await write(1, completed=True, reveal_recipients=["20"]))["ok"]
    assert await reply.ainvoke({"content": "摊牌：Qd Jc。"}) == "ok"
    assert await audience.check("As", "group", False)
    assert await audience.check("白榆-74", "group", False)
    assert await audience.check("Qd", "other-group", False)


async def test_conflicting_save_cannot_register_or_release_items_and_parts_cannot_split_secret():
    from nonebot_plugin_ai_groupmate.agent.task_privacy import TaskAudience, protect_tool
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools

    bot = uuid4().hex
    _, save = create_task_record_tools(bot, "A", False, None)
    args = {
        "name": "保密分工",
        "notes": "密封",
        "expected_version": 0,
        "private_items": [{"recipient": "1", "value": "蓝鲸七号", "reveal_at_end": True}],
    }
    assert json.loads(await save.ainvoke(args))["ok"]
    failed = await save.ainvoke({**args, "notes": "抢先结算", "completed": True, "reveal_recipients": ["1"]})
    assert not json.loads(failed)["ok"]

    @tool
    async def send_ordered_message(parts: list[dict[str, str]]) -> str:
        """Capture an ordered message."""
        raise AssertionError("leaked to transport")

    wrapped = protect_tool(send_ordered_message, TaskAudience(bot, "A", False))
    result = await wrapped.ainvoke({"parts": [{"type": "text", "text": "蓝鲸"}, {"type": "text", "text": "七号"}]})
    assert json.loads(result)["delivery_state"] == "not_attempted"
    assert await TaskAudience(bot, "B", False).check("蓝鲸七号", "B", False) is None


async def test_working_notes_use_refs_and_only_bound_recipient_can_resolve_them(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools
    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool

    bot = uuid4().hex
    read, save = create_task_record_tools(bot, "101", False, None)
    args = {
        "name": "交接",
        "notes": "小林的储物柜口令是MiXeD-7。",
        "expected_version": 0,
        "private_items": [{"recipient": "20", "value": "MiXeD-7"}],
    }
    assert json.loads(await save.ainvoke(args))["ok"]
    record = json.loads(await read.ainvoke({"name": "交接"}))["data"]
    ref = record["private_items"][0]["value"]
    assert ref in record["notes"]
    assert "mixed-7" not in str(record).lower()
    assert json.loads(
        await save.ainvoke({"name": "交接", "notes": record["notes"] + "已备妥", "expected_version": 1})
    )["ok"]
    adapter = AsyncMock()
    members = [SimpleNamespace(id=u, name=u) for u in ("20", "21")]
    adapter.get_members.return_value = members
    sent = []

    async def capture(message, **kwargs):
        sent.append((kwargs["target"].id, str(message)))
        return SimpleNamespace(msg_ids=["77"])

    monkeypatch.setattr(UniMessage, "send", capture)
    async with get_session() as db:
        dm = create_private_message_tool(db, "101", None, adapter, bot_id=bot, bot_name="bot")
        args = {"task_name": "交接", "content": "请用 " + ref}
        assert not json.loads(await dm.ainvoke({**args, "target_user_id": "21"}))["ok"]
        for invalid in ("⟦20:1⟧", "⟦20:1", "⟦0123456789abcdef⟧"):
            failure = json.loads(await dm.ainvoke({**args, "content": ref + " " + invalid, "target_user_id": "20"}))
            assert failure["reason_code"] == "invalid_private_reference"
            assert failure["retryable"]
            assert failure["delivery_state"] == "not_attempted"
        assert sent == []
        assert json.loads(await dm.ainvoke({**args, "target_user_id": "20"}))["ok"]
        assert sent == [("20", "【来自群 101】\n请用 MiXeD-7")]
    after = json.loads(await read.ainvoke({"name": "交接", "purpose": "conclude"}))["data"]
    assert "MiXeD-7" not in str(after)


def test_upgrade_registers_existing_labeled_private_deliveries():
    from importlib import import_module

    import sqlalchemy as sa
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    from nonebot_plugin_ai_groupmate.migrations import f2b071dca945_task_private_items as migration

    verify = import_module("nonebot_plugin_ai_groupmate.migrations.491de30b85a1_task_internal_verification")
    with sa.create_engine("sqlite://").begin() as db, Operations.context(MigrationContext.configure(db)):
        p = migration.P
        db.exec_driver_sql(
            f"CREATE TABLE {p}taskdelivery (id, bot_id, origin, private_origin, task_name, recipient, destination_kind)"
        )
        db.exec_driver_sql(f"CREATE TABLE {p}brainaction (action_id, content, status)")
        for i, (kind, status, content) in enumerate(
            [
                ("private", "confirmed", "你的底牌是：Qd Jc"),
                ("group", "confirmed", "底牌：As"),
                ("private", "confirmed", "你的底牌是：Qd Jc"),
                ("private", "confirmed", "密码：Kh"),
                ("private", "rejected", "底牌：9s"),
                ("private", "confirmed", "身份词：树懒"),
                ("private", "confirmed", "暗号：legacy"),
            ]
        ):
            db.exec_driver_sql(f"INSERT INTO {p}taskdelivery VALUES (?, 'b', 'g', 0, 'game', 'u', ?)", (i, kind))
            db.exec_driver_sql(f"INSERT INTO {p}brainaction VALUES (?,?,?)", (i, content, status))
        migration.upgrade()
        db.exec_driver_sql(f"UPDATE {migration.TABLE} SET reveal_at_end=1 WHERE value='legacy'")
        verify.upgrade()
        assert db.exec_driver_sql(
            f"SELECT value, verify_at_end, reveal_at_end, released FROM {migration.TABLE} ORDER BY value"
        ).all() == [
            ("9s", 0, 0, 0),
            ("jc", 1, 0, 0),
            ("kh", 0, 0, 0),
            ("legacy", 1, 1, 0),
            ("qd", 1, 0, 0),
            ("树懒", 1, 0, 0),
        ]
        verify.downgrade()
        assert "verify_at_end" not in {c["name"] for c in sa.inspect(db).get_columns(migration.TABLE)}
        migration.downgrade()
        assert not sa.inspect(db).has_table(migration.TABLE)


async def test_release_requires_prior_declaration_and_conflicts_roll_back():
    from nonebot_plugin_ai_groupmate.task_disclosure import labeled_items
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools

    assert all(not i.reveal_at_end for i in labeled_items("20", "底牌：Qd Jc"))
    assert [i.value for i in labeled_items("20", "你的口令：687953（请保管）")] == ["687953"]
    read, save = create_task_record_tools(uuid4().hex, "group", False, None)
    base = {"name": "check", "notes": "phase", "expected_version": 0}
    item = {"value": "entry-key", "recipient": "20", "reveal_at_end": True}
    assert not json.loads(
        await save.ainvoke({**base, "private_items": [item], "completed": True, "reveal_recipients": ["20"]})
    )["ok"]
    assert not json.loads(await save.ainvoke({**base, "private_items": [item, {**item, "reveal_at_end": False}]}))[
        "ok"
    ]
    assert json.loads(await save.ainvoke({**base, "private_items": [item]}))["ok"]
    held = json.loads(await read.ainvoke({"name": "check"}))["data"]["private_items"]
    assert json.loads(await save.ainvoke({**base, "expected_version": 1, "private_items": held}))["ok"]
    assert json.loads(await read.ainvoke({"name": "check"}))["data"]["private_items"] == held


async def test_private_settlement_uses_sealed_bids_without_releasing_them():
    from nonebot_plugin_ai_groupmate.agent.task_privacy import TaskAudience
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools

    bot = uuid4().hex
    read, save = create_task_record_tools(bot, "group", False, None)
    base = {"name": "密封报价", "notes": "甲报价1729，乙报价2456；交接口令Cedar-37。", "expected_version": 0}
    bids = [
        {"recipient": who, "value": value, "verify_at_end": True} for who, value in [("甲", "1729"), ("乙", "2456")]
    ]
    credential = {"recipient": "甲", "value": "Cedar-37", "verify_at_end": False}
    assert json.loads(await save.ainvoke({**base, "private_items": [*bids, credential]}))["ok"]

    async def record(purpose):
        return json.loads(await read.ainvoke({"name": base["name"], "purpose": purpose}))["data"]

    for purpose in ("advance", "inspect"):
        data = await record(purpose)
        assert all(i["value"].startswith("⟦") and i["value"] in data["notes"] for i in data["private_items"])
    internal = await record("conclude")
    assert all(it["value"] in internal["notes"] for it in bids)
    assert credential["value"] not in str(internal)
    values = {i["recipient"]: int(i["value"]) for i in internal["private_items"] if i["verify_at_end"]}
    assert min(values, key=values.__getitem__) == "甲"
    audience = TaskAudience(bot, "group", False)
    for bid in bids:
        assert await audience.check(bid["value"], "group", False)
        assert await audience.check(bid["value"], "other", True)
        assert await audience.check(bid["value"], "other-group", False)
    assert not json.loads(
        await save.ainvoke({**base, "expected_version": 1, "private_items": [{**credential, "verify_at_end": True}]})
    )["ok"]
    assert not json.loads(
        await save.ainvoke({**base, "expected_version": 1, "completed": True, "reveal_recipients": ["甲"]})
    )["ok"]
    assert json.loads(
        await save.ainvoke({**base, "expected_version": 1, "completed": True, "notes": internal["notes"] + "甲中选。"})
    )["ok"]
    assert await audience.check("甲中选。", "group", False) is None
    assert await audience.check("报价是1729。", "group", False)
    archived = await record("inspect")
    assert archived["completed"]
    assert not any(i["released"] for i in archived["private_items"])
    assert all(i["value"].startswith("⟦") and i["value"] in archived["notes"] for i in archived["private_items"])
