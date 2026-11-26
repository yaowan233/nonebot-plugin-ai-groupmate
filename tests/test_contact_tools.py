import json
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock

import pytest


@pytest.fixture
def contacts():
    from nonebot_plugin_ai_groupmate.agent.contact_tools import create_contact_tools

    member = lambda uid: SimpleNamespace(id=uid)
    interface = AsyncMock()
    interface.get_members.side_effect = lambda _, gid: {
        "101": [member("10"), member("20")],
        "102": [member("20")],
    }.get(gid, [])
    interface.get_scenes.return_value = [
        SimpleNamespace(id="101", name="读书会"),
        SimpleNamespace(id="102", name="读书会"),
    ]
    bot = Mock(self_id="999", call_api=AsyncMock())
    bot.adapter.get_name.return_value = "OneBot V11"
    db = Mock()
    db.get_bind = None
    tools = create_contact_tools(
        db,
        "10",
        None,
        "10",
        interface,
        bot,
        "bot",
        is_private=True,
        group_delivery=True,
        friend_requests=True,
    )
    return {t.name: t for t in tools}, db, bot, interface


async def test_find_and_deliver_to_shared_group(contacts, monkeypatch):
    from nonebot_plugin_alconna import UniMessage

    tools, db, bot, _ = contacts
    matches = json.loads(await tools["find_shared_group"].ainvoke({"group_name": "读书会"}))
    assert matches["data"]["groups"] == [{"group_id": "101", "name": "读书会"}]
    send = AsyncMock(return_value=SimpleNamespace(msg_ids=[{"message_id": 32}]))
    monkeypatch.setattr(UniMessage, "send", send)
    args = {"content": "我十点到", "group_id": "102"}
    assert not json.loads(await tools["send_group_message"].ainvoke(args))["ok"]
    send.assert_not_awaited()
    args["group_id"] = "101"
    result = json.loads(await tools["send_group_message"].ainvoke(args))
    assert result["data"]["message_id"] == "32"
    assert send.await_args is not None
    assert send.await_args.kwargs["target"].id == "101"
    assert send.await_args.kwargs["bot"] is bot
    received, audit = [call.args[0] for call in db.add.call_args_list]
    assert received.session_id == "101"
    assert "我十点到" in received.content
    assert audit.session_id == "10"
    assert "101" in audit.content


async def test_friend_submission_scope_and_failure(contacts):
    from nonebot.exception import ApiNotAvailable

    tools, _, bot, _ = contacts
    args = {"shared_group_id": "102", "target_user_id": "20", "comment": "联络"}
    request = tools["request_friend"]
    assert not json.loads(await request.ainvoke(args))["ok"]
    bot.call_api.assert_not_awaited()
    args["shared_group_id"] = "101"
    assert json.loads(await request.ainvoke(args))["reason_code"] == "friend_request_submitted"
    bot.call_api.assert_awaited_once_with("add_friend", group_id=101, user_id=20, comment="联络")
    bot.call_api.side_effect = ApiNotAvailable("OneBot V11")
    assert json.loads(await request.ainvoke(args))["reason_code"] == "friend_request_rejected"


async def test_private_to_private_requires_shared_membership(contacts, monkeypatch):
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool

    _, db, _, interface = contacts
    db.commit = AsyncMock()
    db.execute = AsyncMock(return_value=Mock())
    db.execute.return_value.scalars.return_value.first.return_value = None
    private = create_private_message_tool(
        db, "10", None, interface, bot_id="999", bot_name="bot", is_private=True, requester="10"
    )
    send = AsyncMock(return_value=SimpleNamespace(msg_ids=["42"]))
    monkeypatch.setattr(UniMessage, "send", send)
    args = {"target_user_id": "20", "content": "你的私密任务", "shared_group_id": "102"}
    assert not json.loads(await private.ainvoke(args))["ok"]
    send.assert_not_awaited()
    args["shared_group_id"] = "101"
    assert json.loads(await private.ainvoke(args))["ok"]
    assert send.await_args is not None
    target = send.await_args.kwargs["target"]
    assert target.private
    assert target.id == "20"
    assert target.self_id == "999"
    received, audit = [call.args[0] for call in db.add.call_args_list]
    assert "群 101" in received.content
    assert "用户 10" in received.content
    assert "私密任务" not in audit.content


async def test_group_dm_and_recipient_reply(contacts, monkeypatch):
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate.agent.contact_tools import create_contact_tools
    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool

    _, db, bot, interface = contacts
    db.execute = AsyncMock(return_value=Mock())
    db.commit = AsyncMock()
    db.execute.return_value.scalars.return_value.first.return_value = None
    send = AsyncMock(return_value=SimpleNamespace(msg_ids=[{"message_id": 7}]))
    monkeypatch.setattr(UniMessage, "send", send)
    ask = create_private_message_tool(db, "101", None, interface, bot_id="999", bot_name="bot")
    assert json.loads(await ask.ainvoke({"target_user_id": "20", "content": "你几点到？"}))["ok"]
    private_entry = db.add.call_args_list[0].args[0]
    assert private_entry.session_id == "20"
    assert "来自群 101" in private_entry.content
    reply_tools = create_contact_tools(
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
    )
    relay = next(t for t in reply_tools if t.name == "send_group_message")
    assert json.loads(await relay.ainvoke({"group_id": "101", "content": "我十点到"}))["ok"]
    outgoing_targets = [call.kwargs["target"] for call in send.await_args_list]
    assert [(t.id, t.private) for t in outgoing_targets] == [("20", True), ("101", False)]
