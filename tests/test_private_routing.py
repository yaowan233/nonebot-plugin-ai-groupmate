import json
from uuid import uuid4
from types import SimpleNamespace

import pytest


@pytest.fixture
def accounts(monkeypatch):
    from unittest.mock import Mock

    from nonebot.adapters import Bot as BaseBot
    from nonebot.adapters.onebot.v11 import Bot, Adapter

    from nonebot_plugin_ai_groupmate.agent import private_routing

    owner_id, sender_id, member, group = (str(uuid4().int)[:18] for _ in range(4))
    friends = {owner_id: [], sender_id: [member]}
    sends = []
    failures = {}

    async def api(bot, name, **data):
        if name == "get_friend_list":
            if bot.self_id in failures and failures[bot.self_id] == "lookup":
                raise TimeoutError
            return [{"user_id": int(u)} for u in friends[bot.self_id]]
        sends.append((bot.self_id, name, data))
        if failures.get(bot.self_id) == "send":
            raise TimeoutError
        return {"message_id": 900 + len(sends)}

    adapter = Mock(spec=Adapter)
    adapter.get_name.return_value = "OneBot V11"
    adapter._call_api = api
    host, sibling = Bot(adapter, owner_id), Bot(adapter, sender_id)
    online = {b.self_id: b for b in (host, sibling)}
    monkeypatch.setattr(private_routing, "get_bots", lambda: online)

    async def balanced(bot, name, **data):
        assert not name.startswith("send_"), "a pinned send entered the group load balancer"
        return await BaseBot.call_api(bot, name, **data)

    monkeypatch.setattr(Bot, "call_api", balanced)
    return host, sibling, online, member, group, friends, sends, failures


async def test_friend_only_on_other_bot_replies_through_task_owner(accounts, monkeypatch):
    from unittest.mock import AsyncMock

    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent import contact_tools
    from nonebot_plugin_ai_groupmate.agent.task_privacy import TaskAudience
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools
    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool
    from nonebot_plugin_ai_groupmate.agent.task_delivery import inbox_context

    host, b, online, user, group, _, sends, _ = accounts
    read, save = create_task_record_tools(host.self_id, group, False, None)
    private_item = {"recipient": user, "value": "sealed-896"}
    assert json.loads(
        await save.ainvoke({"name": "交接", "notes": "等待", "expected_version": 0, "private_items": [private_item]})
    )["ok"]
    group_members = [SimpleNamespace(id=user, name="成员")]
    owner_interface = AsyncMock()
    owner_interface.get_members.return_value = group_members
    other_interface = AsyncMock()
    other_interface.get_members.return_value = []
    monkeypatch.setattr(contact_tools, "get_interface", lambda bot: owner_interface if bot is host else None)
    async with get_session() as db:
        dm = create_private_message_tool(
            db,
            group,
            None,
            owner_interface,
            bot_id=host.self_id,
            bot=host,
            bot_name="bot",
            group_members=group_members,
            platform="OneBot V11",
        )
        sent = json.loads(
            await dm.ainvoke(
                {
                    "target_user_id": user,
                    "task_name": "交接",
                    "reply_topic": "进度",
                    "content": "sealed-896，完成后回复。",
                }
            )
        )
        assert sent["data"]["sender_bot_id"] == b.self_id
        assert (sends[0][0], sends[0][1], sends[0][2]["user_id"]) == (b.self_id, "send_private_msg", int(user))
        assert group in await inbox_context(db, b.self_id, user)
        assert not await inbox_context(db, host.self_id, user)
        guard = TaskAudience(b.self_id, user, True)
        assert await guard.check("sealed-896", group, False)
        assert await guard.check("sealed-896", user, True) is None
        relay = contact_tools.create_contact_tools(
            db,
            user,
            None,
            user,
            other_interface,
            b,
            "bot",
            is_private=True,
            group_delivery=True,
            friend_requests=False,
            inbound_text="完成",
            inbound_id="msg-1",
            platform="OneBot V11",
        )[1]
        args = {"group_id": group, "content": "已完成"}
        online.pop(host.self_id)
        assert json.loads(await relay.ainvoke(args))["delivery_state"] == "not_attempted"
        assert group in await inbox_context(db, b.self_id, user)
        online[host.self_id] = host
        assert json.loads(await relay.ainvoke(args))["ok"]
        assert not json.loads(await relay.ainvoke(args))["ok"]
        assert len(sends) == 2
        assert (sends[-1][0], sends[-1][1], sends[-1][2]["group_id"]) == (host.self_id, "send_group_msg", int(group))
        other_interface.get_members.assert_not_awaited()
    data = json.loads(await read.ainvoke({"name": "交接"}))["data"]
    assert data["deliveries"][0]["reply_state"] == "answered"
    assert data["deliveries"][0]["sender_bot_id"] == b.self_id
    assert "已完成" in data["notes"]


async def test_sender_preference_pinning_and_inconclusive_friend_checks(accounts):
    from unittest.mock import AsyncMock

    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools
    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool
    from nonebot_plugin_ai_groupmate.agent.private_routing import private_sender

    host, b, online, user, group, friends, sends, failures = accounts
    async with get_session() as db:

        async def choose(name=""):
            return await private_sender(host, group, False, name, user)

        async def route_error(name=""):
            sender, error = await choose(name)
            assert sender is None
            assert error is not None
            return json.loads(error)

        friends[host.self_id] = [user]
        assert (await choose())[0] is host
        friends[host.self_id] = []
        _, save = create_task_record_tools(host.self_id, group, False, None)

        async def task(name):
            assert json.loads(await save.ainvoke({"name": name, "notes": "pending", "expected_version": 0}))["ok"]

        await task("first")
        dm = create_private_message_tool(
            db,
            group,
            None,
            AsyncMock(),
            bot_id=host.self_id,
            bot=host,
            bot_name="bot",
            group_members=[SimpleNamespace(id=user, name="成员")],
            platform="OneBot V11",
        )
        args = {"target_user_id": user, "task_name": "first", "content": "first step"}
        first = json.loads(await dm.ainvoke(args))
        assert first["ok"]
        friends[host.self_id] = [user]
        assert (await choose())[0] is b
        online.pop(b.self_id)
        assert (await route_error("first"))["reason_code"] == "friend_route_unavailable"
        online[b.self_id] = b
        friends[b.self_id] = []
        err = await route_error("first")
        assert err["data"]["sender_bot_id"] == b.self_id
        assert (await choose())[0] is host
        friends[host.self_id] = []
        assert (await route_error())["data"]["sender_bot_id"] == host.self_id
        failures[b.self_id] = "lookup"
        assert (await route_error())["reason_code"] == "friend_route_unavailable"
        failures[b.self_id] = "send"
        friends[b.self_id] = [user]
        await task("second")
        args["task_name"] = "second"
        assert json.loads(await dm.ainvoke(args))["delivery_state"] == "unknown"
        friends[host.self_id] = [user]
        failures.clear()
        assert not json.loads(await dm.ainvoke(args))["ok"]
        assert len(sends) == 2


def test_migration_preserves_legacy_inbox_and_scopes_event_dedup_to_sender():
    from importlib import import_module

    import sqlalchemy as sa
    from sqlalchemy.exc import IntegrityError
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    m = import_module("nonebot_plugin_ai_groupmate.migrations.32bf7a51cdc3_private_sender")
    table = m.TABLE
    with sa.create_engine("sqlite://").begin() as db, Operations.context(MigrationContext.configure(db)):
        db.exec_driver_sql(
            f"CREATE TABLE {table}(bot_id TEXT,recipient TEXT,reply_event TEXT,reply_state TEXT,CONSTRAINT uq_task_delivery_reply_event UNIQUE(bot_id,recipient,reply_event))"
        )
        db.exec_driver_sql(f"CREATE INDEX ix_task_delivery_inbox ON {table}(bot_id,recipient,reply_state)")
        db.exec_driver_sql(f"INSERT INTO {table} VALUES('A','user','evt','waiting')")
        m.upgrade()
        assert db.exec_driver_sql(f"SELECT sender_bot_id,reply_state FROM {table}").one() == ("A", "waiting")
        with pytest.raises(IntegrityError):
            db.exec_driver_sql(
                f"INSERT INTO {table}(bot_id,sender_bot_id,recipient,reply_event) VALUES('B','A','user','evt')"
            )
        db.exec_driver_sql(
            f"INSERT INTO {table}(bot_id,sender_bot_id,recipient,reply_event) VALUES('A','B','user','evt')"
        )
        with pytest.raises(RuntimeError, match="无法无损降级"):
            m.downgrade()
        db.exec_driver_sql(f"DELETE FROM {table} WHERE sender_bot_id='B'")
        m.downgrade()
        assert db.exec_driver_sql(f"SELECT * FROM {table}").one() == ("A", "user", "evt", "waiting")


async def _start_invitation(accounts, monkeypatch, *, task="", native=False):
    from unittest.mock import AsyncMock

    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent import friendship
    from nonebot_plugin_ai_groupmate.agent.contact_tools import create_contact_tools
    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool

    host, sibling, online, user, group, friends, sends, _ = accounts
    friends[sibling.self_id] = []
    monkeypatch.setattr(friendship, "get_bots", lambda: online)
    interface = AsyncMock()
    interface.get_members.return_value = [SimpleNamespace(id=user), SimpleNamespace(id="100")]
    monkeypatch.setattr(friendship, "get_interface", lambda bot: interface)
    pending = {}
    async with get_session() as db:
        dm = create_private_message_tool(db, group, None, interface, bot_id=host.self_id, bot_name="bot",
                                         bot=host, requester="100", platform="OneBot V11", pending=pending)
        result = json.loads(await dm.ainvoke({"content": "只给你的试听版", "target_user_id": user, "task_name": task}))
        assert result["reason_code"] == "friend_required"
        contacts = create_contact_tools(db, group, None, "100", interface, host, "bot", is_private=False,
                                        group_delivery=False, friend_requests=True, pending=pending, native_friend=native)
        invite = next(t for t in contacts if t.name == "request_friend")
        args = {"target_user_id": user, "comment": "交换一下各自的选择"}
        result = json.loads(await invite.ainvoke(args))
        assert result["reason_code"] == ("friend_request_submitted" if native else "friend_invited")
        assert not json.loads(await invite.ainvoke(args))["ok"]
    assert len(sends) == 1
    assert sends[0][1] == ("add_friend" if native else "send_group_msg")
    assert "只给你的试听版" not in str(sends)
    return friendship


async def test_friend_request_requires_live_invitation_and_confirmed_relationship(accounts, monkeypatch):
    import asyncio

    from nonebot.adapters.onebot.v11 import FriendRequestEvent, FriendAddNoticeEvent

    from nonebot_plugin_ai_groupmate import plugin_config

    # The existing invitation-only mode must still work with autonomous decisions disabled.
    monkeypatch.setattr(plugin_config, "agent_event_decisions_enabled", False)
    host, sibling, _, user, _, friends, sends, _ = accounts
    module = await _start_invitation(accounts, monkeypatch)
    request = FriendRequestEvent(time=int(module.utcnow().replace(tzinfo=module.timezone.utc).timestamp()),
                                 self_id=int(host.self_id), post_type="request", request_type="friend",
                                 user_id=int(user), flag="original", comment="")
    await module.handle_friend_event(sibling, request)
    await module.handle_friend_event(host, request.model_copy(update={"user_id": 222}))
    await module.handle_friend_event(host, request.model_copy(update={"time": request.time - 3600}))
    assert len(sends) == 1
    await asyncio.gather(*(module.handle_friend_event(host, request) for _ in range(2)))
    assert sends[1:] == [(host.self_id, "set_friend_add_request", {"flag": "original", "approve": True})]
    notice = FriendAddNoticeEvent(time=request.time, self_id=request.self_id, post_type="notice",
                                  notice_type="friend_add", user_id=request.user_id)
    await module.handle_friend_event(host, notice)
    assert len(sends) == 2
    friends[host.self_id] = [user]
    await asyncio.gather(*(module.handle_friend_event(host, notice) for _ in range(2)))
    await module.poll_invitations()
    assert len(sends) == 3
    assert sends[-1][:2] == (host.self_id, "send_private_msg")
    assert "只给你的试听版" in str(sends[-1])


@pytest.mark.parametrize("case", ["cancelled", "expired", "missed", "unknown", "changed", "declined"])
async def test_invitation_recovery_and_stop_conditions(accounts, monkeypatch, case):
    from datetime import timedelta

    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools

    host, _, _, user, group, friends, sends, failures = accounts
    task = "一次任务" if case == "changed" else ""
    _, save = create_task_record_tools(host.self_id, group, False, None)
    if task:
        await save.ainvoke({"name": task, "notes": "初稿", "expected_version": 0})
    module = await _start_invitation(accounts, monkeypatch, task=task, native=case == "missed")
    if case == "cancelled":
        await module.cancel_invitations(host.self_id, group, "100", recipient=user)
    if case == "declined":
        await module.cancel_invitations(host.self_id, group, user)
    if case == "changed":
        await save.ainvoke({"name": task, "notes": "已改", "expected_version": 1})
    if case == "expired":
        late = module.utcnow() + timedelta(days=2)
        monkeypatch.setattr(module, "utcnow", lambda: late)
    if case == "unknown":
        failures[host.self_id] = "send"
    friends[host.self_id] = [user]
    await module.poll_invitations()
    await module.poll_invitations()
    assert len(sends) == (2 if case in {"missed", "unknown"} else 1)
    async with get_session() as db:
        row = await db.get(module.FriendInvitation, (host.self_id, user))
        assert row is None or not row.payload
        if case == "unknown":
            assert row is not None
            assert row.status == "unknown"


async def test_native_friend_api_rejection_never_turns_into_an_invitation(accounts, monkeypatch):
    from unittest.mock import AsyncMock

    from nonebot.exception import ApiNotAvailable

    from nonebot_plugin_ai_groupmate.agent import friendship
    from nonebot_plugin_ai_groupmate.agent.contact_tools import create_contact_tools

    host, sibling, online, user, group, friends, sends, _ = accounts
    friends[sibling.self_id] = []
    monkeypatch.setattr(friendship, "get_bots", lambda: online)
    interface = AsyncMock()
    interface.get_members.return_value = [SimpleNamespace(id=user), SimpleNamespace(id="100")]
    original_api = host.adapter._call_api

    async def reject(bot, name, **data):
        if name == "add_friend":
            sends.append((bot.self_id, name, data))
            raise ApiNotAvailable("OneBot V11")
        return await original_api(bot, name, **data)

    monkeypatch.setattr(host.adapter, "_call_api", reject)
    contacts = create_contact_tools(None, "100", None, "100", interface, host, "bot",
                                    is_private=True, group_delivery=False, friend_requests=True, native_friend=True)
    request = next(t for t in contacts if t.name == "request_friend")
    args = {"shared_group_id": group, "target_user_id": user, "comment": "联络"}
    assert json.loads(await request.ainvoke(args))["reason_code"] == "friend_request_rejected"
    await request.ainvoke(args)
    assert sends == [(host.self_id, "add_friend", {"group_id": int(group), "user_id": int(user), "comment": "联络"})]
