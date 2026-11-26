import json
from uuid import uuid4

import pytest
from langchain.tools import tool


@pytest.mark.asyncio
async def test_stage_bound_draw_refund_and_replayed_delivery(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import task_rounds
    from nonebot_plugin_ai_groupmate.agent.task_privacy import TaskAudience, protect_tool
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools
    from nonebot_plugin_ai_groupmate.agent.task_delivery import TaskBinding

    owner = uuid4().hex
    binding = TaskBinding()
    read, save = create_task_record_tools(owner, "g", False, None, binding)
    manage = task_rounds.create_round_tool(owner, "g", False, None, binding)
    # Reproduce the old hand protecting every face, and force the new hand to reuse them.
    deck = [r + s for r in "23456789TJQKA" for s in "cdhs"]
    assert json.loads(
        await save.ainvoke(
            {
                "name": "legacy",
                "notes": "old deck",
                "expected_version": 0,
                "private_items": [{"recipient": "someone", "value": v} for v in deck],
            }
        )
    )["ok"]
    monkeypatch.setattr(task_rounds, "shuffle", lambda values: None)

    async def call(action, name="hand", **kw):
        return json.loads(await manage.ainvoke(dict(action=action, name=name, **kw)))

    plan = {"players": ["player", owner], "opening": {"player": 1000, owner: 1000}}
    opened = (await call("open", plan=plan))["data"]
    ref = " ".join(opened["hands"]["player"]["refs"])
    assert "values" not in opened["hands"]["player"]
    assert len(opened["hands"][owner]["values"]) == 2
    assert opened["board"] == []
    assert not any(face in str(opened["board"]) for face in deck)
    guard = TaskAudience(owner, "g", False)
    assert await guard.check(deck[0], "player", True)
    from nonebot_plugin_ai_groupmate.agent.task_rounds import render_material

    async def render(name, refs, recipient=None):
        return await render_material(owner, "g", False, name, refs, recipient)

    assert deck[0] in await render("hand", ref, "player")
    with pytest.raises(ValueError, match="不匹配"):
        await render("hand", ref, owner)
    with pytest.raises(ValueError, match="不匹配"):
        await render("hand", ref)
    bet = (await call("update", expected_version=opened["version"], committed={"player": 60, owner: 60}))["data"]
    flop = (await call("advance", expected_version=bet["version"], stage=1))["data"]
    assert flop["pot"] == 120
    assert len(flop["board"]) == 3
    assert (
        "values"
        not in (
            json.loads(await read.ainvoke({"name": "hand", "purpose": "conclude"}))["data"]["round"]["hands"]["player"]
        )
    )
    sent = []

    @tool
    async def reply_user(content: str) -> str:
        """Capture public output."""
        sent.append(content)
        from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success

        return tool_success("sent", "sent", data={"message_id": "10001"}, delivery_state="completed")

    public = protect_tool(reply_user, guard, binding)
    refs = " ".join(card["ref"] for card in flop["board"])
    assert json.loads(await public.ainvoke({"content": refs}))["ok"]
    assert all(card["value"] in sent[-1] for card in flop["board"])
    assert json.loads(await public.ainvoke({"content": flop["board"][0]["value"]}))["ok"] is False
    assert json.loads(await public.ainvoke({"content": ref}))["ok"] is False
    result = (await call("restart", expected_version=flop["version"], new_name="hand2"))["data"]
    assert result["pot"] == 0
    assert result["balances"] == plan["opening"]
    assert (await call("restart", expected_version=flop["version"], new_name="hand2"))["data"] == result
    assert not (await call("restart", expected_version=flop["version"], new_name="other"))["ok"]
    with pytest.raises(ValueError, match="当前有效轮次"):
        await render("hand", ref, "player")
    with pytest.raises(ValueError, match="不匹配"):
        await render("hand2", ref, "player")
    old = json.loads(await read.ainvoke({"name": "hand"}))["data"]
    assert old["completed"]
    assert old["round"]["refund"] == {"player": 60, owner: 60}
    assert old["round"]["balances"] == plan["opening"]
    assert not json.loads(await save.ainvoke({"name": "hand", "expected_version": old["version"], "notes": "reopen"}))[
        "ok"
    ]
    # A fresh Agent invocation can resume persisted allocations without rerolling them.
    again = json.loads(await read.ainvoke({"name": "hand2"}))["data"]["round"]
    assert again["hands"]["player"]["refs"] == result["hands"]["player"]["refs"]
    assert deck[0] in await render("hand2", " ".join(again["hands"]["player"]["refs"]), "player")


async def test_inflight_dm_blocks_void_and_each_recipient_gets_only_one_allocation(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate.agent.task_rounds import create_round_tool
    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool

    bot = uuid4().hex
    manage = create_round_tool(bot, "group", False, None, None)

    async def call(action, **kw):
        return json.loads(await manage.ainvoke(dict(name="round", action=action, **kw)))

    plan = {"players": ["20", "21"], "opening": {"20": 1000, "21": 1000}}
    data = (await call("open", plan=plan))["data"]
    refs = " ".join(data["hands"]["20"]["refs"])
    started, finish = asyncio.Event(), asyncio.Event()
    sent = []

    async def transport(message, target, **kw):
        sent.append((target.id, str(message)))
        started.set()
        await finish.wait()
        return SimpleNamespace(msg_ids=["77"])

    monkeypatch.setattr(UniMessage, "send", transport)
    async with get_session() as db:
        dm = create_private_message_tool(
            db,
            "group",
            None,
            AsyncMock(),
            bot_id=bot,
            bot_name="bot",
            group_members=[SimpleNamespace(id=p, name=p) for p in plan["players"]],
        )

        async def deliver(p, **kw):
            return json.loads(await dm.ainvoke(dict(target_user_id=p, content=refs, task_name="round", **kw)))

        assert not (await deliver("21"))["ok"]
        sending = asyncio.create_task(deliver("20"))
        await asyncio.wait_for(started.wait(), 5)
        try:
            assert not (await call("restart", new_name="next", expected_version=1))["ok"]
            assert (await call("inspect"))["data"]["version"] == 1
        finally:
            finish.set()
        receipt = await sending
        assert receipt["ok"]
        assert (await deliver("20", after_delivery_id=receipt["data"]["delivery_id"]))[
            "reason_code"
        ] == "delivery_already_attempted"
        assert len(sent) == 1
        a, b = await asyncio.gather(
            call("restart", new_name="next", expected_version=1), call("restart", new_name="other", expected_version=1)
        )
        assert [a["ok"], b["ok"]].count(True) == 1
        assert not (await deliver("20"))["ok"]
        assert len(sent) == 1


async def test_custom_stage_reuse_and_legacy_secret_remains_guarded(monkeypatch):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent import task_rounds
    from nonebot_plugin_ai_groupmate.model import AgentTaskRecord
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools

    bot = uuid4().hex
    monkeypatch.setattr(task_rounds, "shuffle", lambda values: None)
    manage = task_rounds.create_round_tool(bot, "group", False, None, None)
    _, save = create_task_record_tools(bot, "group", False, None)
    assert json.loads(
        await save.ainvoke(
            {
                "name": "secret",
                "notes": "old",
                "expected_version": 0,
                "private_items": [{"value": "口令甲", "recipient": "owner"}],
            }
        )
    )["ok"]

    async def call(action, name="draw", **kw):
        return json.loads(await manage.ainvoke(dict(action=action, name=name, **kw)))

    plan = {"source": "custom", "players": ["20", "21"], "pool": ["口令甲", "苹果", "香蕉"], "stages": [1]}
    data = (await call("open", plan=plan))["data"]

    async def render(name, refs, recipient=None, group="group"):
        return await task_rounds.render_material(bot, group, False, name, " ".join(refs), recipient)

    with pytest.raises(ValueError, match="保密规则"):
        await render("draw", data["hands"]["20"]["refs"], "20")
    assert "苹果" in await render("draw", data["hands"]["21"]["refs"], "21")
    async with get_session() as db:
        row = await db.get(AgentTaskRecord, (bot, "group", False, "draw"))
        assert row is not None and row.round_state is not None
        state = row.round_state
        future = [state["stages"][0][0]["ref"]]
    with pytest.raises(ValueError, match="不匹配"):
        await render("draw", future)
    assert not (await call("advance", stage=2, expected_version=1))["ok"]
    revealed = (await call("advance", stage=1, expected_version=1))["data"]
    assert revealed["public_refs"] == future
    assert "香蕉" in await render("draw", future)
    assert not (await call("settle", expected_version=2))["ok"]
    newer = (await call("restart", new_name="fresh", expected_version=2))["data"]
    assert "苹果" in await render("fresh", newer["hands"]["21"]["refs"], "21")
    with pytest.raises(ValueError, match="当前有效轮次"):
        await render("fresh", newer["hands"]["21"]["refs"], "21", group="other")
    separate = (await call("open", name="independent", plan=plan))["data"]
    assert "苹果" in await render("independent", separate["hands"]["21"]["refs"], "21")


async def test_legacy_restart_requires_complete_ledger_and_unused_successor():
    from nonebot_plugin_ai_groupmate.agent.task_rounds import create_round_tool
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools

    bot = uuid4().hex
    read, save = create_task_record_tools(bot, "g", False, None)
    manage = create_round_tool(bot, "g", False, None, None)
    for name in ["legacy", "occupied"]:
        assert json.loads(await save.ainvoke({"name": name, "notes": "in progress", "expected_version": 0}))["ok"]
    plan = {"players": ["a", "b"], "opening": {"a": 1000, "b": 1000}}
    args = {"action": "restart", "name": "legacy", "expected_version": 1, "plan": plan}
    for name, contributions in [("fresh", {"a": 60}), ("occupied", {"a": 60, "b": 60})]:
        assert not json.loads(await manage.ainvoke({**args, "committed": contributions, "new_name": name}))["ok"]
    assert not json.loads(await read.ainvoke({"name": "legacy"}))["data"]["completed"]
    result = json.loads(await manage.ainvoke({**args, "committed": {"a": 60, "b": 60}, "new_name": "fresh"}))["data"]
    assert result["balances"] == plan["opening"]
    assert result["pot"] == 0
    assert json.loads(await read.ainvoke({"name": "legacy"}))["data"]["round"]["refund"] == {"a": 60, "b": 60}


def test_deck_and_side_pots():
    from nonebot_plugin_ai_groupmate.agent.task_rounds import (
        RoundPlan,
        hand_rank,
        new_round,
        round_view,
        progress_round,
    )

    players = ["button", "left", "right"]
    state = new_round(RoundPlan(players=players, opening=dict(zip(players, [30, 60, 90], strict=True))))
    cards = [
        i for batch in [*state["hands"].values(), *state["stages"], state["burns"], state["stock"]] for i in batch
    ]
    for key in ("value", "ref"):
        assert len({i[key] for i in cards}) == len(cards) == 52
    assert len(state["burns"]) == 3
    for p, hand in zip(players, [["Ah", "As"], ["Kh", "Ks"], ["Qh", "Qs"]], strict=True):
        state["hands"][p] = [{"value": c, "ref": c} for c in hand]
    state["stages"] = [[{"value": c, "ref": c} for c in stage] for stage in [["2c", "3c", "4d"], ["8s"], ["Th"]]]
    progress_round(state, "update", {"button": 30, "left": 60, "right": 90}, None, None, None)
    for stage in [1, 2, 3]:
        progress_round(state, "advance", None, None, stage, None)
        assert "values" not in round_view(state, "right")["hands"]["button"]
    progress_round(state, "settle", None, None, None, None)
    assert round_view(state, "right")["balances"] == {"button": 90, "left": 60, "right": 30}
    assert [pot["amount"] for pot in state["pots"]] == [90, 60, 30]
    assert hand_rank(["Ac", "2h", "3d", "4s", "5h"]) < hand_rank(["2c", "3h", "4d", "5s", "6h"])
    assert hand_rank(["Ac", "Ad", "Ah", "2s", "2h"]) > hand_rank(["2c", "5c", "7c", "8c", "Tc"])


def test_round_migration_preserves_vintage_task_and_guards_funded_round():
    from sqlalchemy import text, create_engine
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    from nonebot_plugin_ai_groupmate.migrations import (
        d1c62a93ab74_task_rounds as migration,
        d62e1a9f730b_add_agent_task_record as original,
    )

    with create_engine("sqlite://").begin() as conn, Operations.context(MigrationContext.configure(conn)):
        original.upgrade()
        table = migration.TABLE
        conn.execute(
            text(
                f"insert into {table} (bot_id,session_id,is_private,name,notes,version,completed,updated_at) values ('bot','g',0,'old','hello',2,0,CURRENT_TIMESTAMP)"
            )
        )
        migration.upgrade()
        assert conn.execute(text(f"select notes,version,round_state from {table}")).one() == ("hello", 2, None)
        conn.execute(text(f"update {table} set round_state='{{}}'"))
        with pytest.raises(RuntimeError, match="无法无损降级"):
            migration.downgrade()
        conn.execute(text(f"update {table} set round_state=NULL"))
        migration.downgrade()
        assert conn.scalar(text(f"select notes from {table}")) == "hello"


async def test_each_street_requires_confirmed_publication_before_settlement():
    from nonebot_plugin_ai_groupmate.agent.task_rounds import create_round_tool
    from nonebot_plugin_ai_groupmate.agent.task_privacy import TaskAudience, protect_tool
    from nonebot_plugin_ai_groupmate.agent.tool_results import tool_success
    from nonebot_plugin_ai_groupmate.agent.task_delivery import TaskBinding

    host = uuid4().hex
    binding = TaskBinding()
    sent = []

    @tool
    async def reply_user(content: str) -> str:
        """Record a group post with its platform receipt."""
        sent.append(content)
        return tool_success(
            "reply_sent", "sent", data={"message_id": str(100 + len(sent))}, delivery_state="completed"
        )

    reply = protect_tool(reply_user, TaskAudience(host, "g", False), binding)

    async def call(action, **kw):
        manage = create_round_tool(host, "g", False, None, binding)
        return json.loads(await manage.ainvoke(dict(name="table", action=action, **kw)))

    await call("open", plan={"players": ["p", host], "opening": {"p": 1000, host: 1000}})
    await call("update", committed={"p": 60}, expected_version=1)
    assert not (await call("advance", stage=1, expected_version=2))["ok"]
    data = (await call("update", committed={host: 60}, expected_version=2))["data"]
    for stage, size in [(1, 3), (2, 1), (3, 1)]:
        data = (await call("advance", expected_version=data["version"], stage=stage))["data"]
        assert "values" not in data["hands"]["p"]
        assert len(data["public_refs"]) == size
        assert not (await call("settle", expected_version=data["version"]))["ok"]
        refs = {"content": " ".join(data["public_refs"])}
        assert json.loads(await reply.ainvoke(refs))["ok"]
        assert json.loads(await reply.ainvoke(refs))["reason_code"] == "delivery_already_attempted"
    assert len(sent) == 3
    assert not (await call("settle", expected_version=data["version"], committed={host: 61}))["ok"]
    result = (await call("settle", expected_version=data["version"]))["data"]
    assert result["completed"]
    assert result["pot"] == 0
    assert sum(result["balances"].values()) == 2000
    assert sum(result["payouts"].values()) == 120
    assert len(result["hands"]["p"]["values"]) == 2
    assert not (await call("restart", expected_version=result["version"], new_name="extra"))["ok"]
