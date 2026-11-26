import json
from uuid import uuid4
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock

import pytest


@pytest.fixture
def transport(monkeypatch):
    from nonebot_plugin_alconna import UniMessage

    bot = Mock(self_id=uuid4().hex)
    interface = AsyncMock()
    interface.get_members.return_value = [SimpleNamespace(id="20", name="小林")]
    send = AsyncMock(return_value=SimpleNamespace(msg_ids=[{"message_id": "77"}]))
    monkeypatch.setattr(UniMessage, "send", send)
    return bot, interface, send


async def dispatch(db, bot, interface, group, topic, content):
    from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools
    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool

    _, save = create_task_record_tools(bot.self_id, group, False, None)
    await save.ainvoke({"name": topic, "notes": "待联系", "expected_version": 0})
    tool = create_private_message_tool(db, group, None, interface, bot_id=bot.self_id, bot_name="Bot")
    result = await tool.ainvoke({"target_user_id": "20", "content": content, "task_name": topic, "reply_topic": topic})
    await db.commit()
    return json.loads(result)


async def test_lost_ack_survives_new_session_and_reworded_retry(transport):
    from nonebot_plugin_orm import get_session

    bot, interface, send = transport
    send.side_effect = TimeoutError("receipt lost")
    async with get_session() as db:
        assert (await dispatch(db, bot, interface, "101", "布场", "请调音响"))["delivery_state"] == "unknown"
    send.side_effect = None
    async with get_session() as db:
        await dispatch(db, bot, interface, "101", "布场", "麻烦你负责调音响")
    assert send.await_count == 1


async def test_ambiguous_answer_cannot_be_relayed_to_either_group(transport):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent.contact_tools import create_contact_tools

    bot, interface, send = transport
    async with get_session() as db:
        for group, topic in [("101", "球场"), ("102", "餐厅")]:
            send.return_value = SimpleNamespace(msg_ids=[{"message_id": group + "-dm"}])
            assert (await dispatch(db, bot, interface, group, topic, f"几点到{topic}？"))["ok"]
        send.reset_mock()
        tools = create_contact_tools(
            db,
            "20",
            None,
            "20",
            interface,
            bot,
            "Bot",
            is_private=True,
            group_delivery=True,
            friend_requests=False,
        )
        relay = next(t for t in tools if t.name == "send_group_message")
        for group in ("101", "102"):
            assert not json.loads(await relay.ainvoke({"group_id": group, "content": "七点到"}))["ok"]
        send.assert_not_awaited()
        tools = create_contact_tools(
            db,
            "20",
            None,
            "20",
            interface,
            bot,
            "Bot",
            is_private=True,
            group_delivery=True,
            friend_requests=False,
            inbound_text="七点说的是球场。餐厅还没定。",
            inbound_id="reply-1",
        )
        relay = next(t for t in tools if t.name == "send_group_message")
        assert not json.loads(await relay.ainvoke({"group_id": "102", "content": "七点到餐厅"}))["ok"]
        assert json.loads(await relay.ainvoke({"group_id": "101", "content": "小林七点到球场"}))["ok"]
        assert not json.loads(await relay.ainvoke({"group_id": "102", "content": "七点到餐厅"}))["ok"]
        assert send.await_count == 1
        quoted_tools = create_contact_tools(
            db,
            "20",
            None,
            "20",
            interface,
            bot,
            "Bot",
            is_private=True,
            group_delivery=True,
            friend_requests=False,
            inbound_text="改成八点",
            inbound_id="reply-2",
            quoted_id="101-dm",
        )
        relay = next(t for t in quoted_tools if t.name == "send_group_message")
        assert not json.loads(await relay.ainvoke({"group_id": "102", "content": "改成八点"}))["ok"]
        assert send.await_count == 1
        from nonebot_plugin_ai_groupmate.agent.task_records import create_task_record_tools

        for group, name, state in [("101", "球场", "answered"), ("102", "餐厅", "waiting")]:
            read, _ = create_task_record_tools(bot.self_id, group, False, None)
            record = json.loads(await read.ainvoke({"name": name}))["data"]
            assert record["deliveries"][0]["reply_state"] == state
            assert ("七点" in record["notes"]) == (state == "answered")


async def test_receipts_use_recipient_and_task_not_wording(transport):
    from nonebot_plugin_orm import get_session

    bot, interface, send = transport
    async with get_session() as db:
        assert (await dispatch(db, bot, interface, "101", "排班", "请布场"))["ok"]
        resumed = await dispatch(db, bot, interface, "101", "排班", "请负责布场")
        assert resumed["data"]["state"] == "sent"
        assert send.await_count == 1
        assert (await dispatch(db, bot, interface, "101", "餐厅", "请订位"))["ok"]
        assert send.await_count == 2


async def test_rejected_delivery_can_retry_and_confirmed_step_can_have_one_followup(transport):
    from nonebot.exception import ActionFailed
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent.private_tools import create_private_message_tool

    bot, interface, send = transport
    async with get_session() as db:
        send.side_effect = ActionFailed("mock")
        assert not (await dispatch(db, bot, interface, "101", "布场", "请调音响"))["ok"]
        send.side_effect = None
        retry = await dispatch(db, bot, interface, "101", "布场", "请调音响")
        assert retry["ok"]
        tool = create_private_message_tool(db, "101", None, interface, bot_id=bot.self_id, bot_name="Bot")
        followup = {"target_user_id": "20", "content": "请在六点试音", "task_name": "布场", "after_delivery_id": retry["data"]["delivery_id"]}
        assert json.loads(await tool.ainvoke(followup))["ok"]
        followup["content"] = "六点试一下音响"
        assert json.loads(await tool.ainvoke(followup))["data"]["state"] == "sent"
        assert send.await_count == 3
