import ast
import json
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


@pytest.fixture
async def history_db(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import interaction_tools
    from nonebot_plugin_ai_groupmate.model import ChatHistory, StructuredMessage, HistoryMessageIndex

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'history.sqlite3'}")
    async with engine.begin() as connection:
        await connection.run_sync(ChatHistory.__table__.create)
        await connection.run_sync(HistoryMessageIndex.__table__.create)
        await connection.run_sync(StructuredMessage.__table__.create)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(interaction_tools, "get_session", sessions)
    yield sessions
    await engine.dispose()


async def seed(sessions, rows):
    from nonebot_plugin_ai_groupmate.model import ChatHistory

    async with sessions() as session:
        for index, overrides in enumerate(rows):
            session.add(
                ChatHistory(
                    **{"msg_id": index + 1, "session_id": "group-1", "user_id": str(index + 1), "user_name": f"成员{index + 1}", "content_type": "text", "content": "默认测试消息正文", "media_id": None, "created_at": datetime(2026, 7, 9, 15, 50) + timedelta(seconds=index), **overrides},
                )
            )
        await session.commit()


def tools(*, request_id=None):
    from nonebot_plugin_ai_groupmate.agent.interaction_tools import create_interaction_history_tools

    return {tool.name: tool for tool in create_interaction_history_tools("group-1", request_id, bot_user_ids=("bot-id",))}


async def invoke(tool, **kwargs):
    return json.loads(await tool.ainvoke(kwargs))


async def test_recent_history_orders_by_time_pages_and_stays_in_group(history_db):
    from nonebot_plugin_ai_groupmate.agent.interaction_tools import create_interaction_history_tools

    now = datetime.now()
    await seed(history_db, [
        {"created_at": now - timedelta(minutes=2), "content": "较早"},
        {"created_at": now - timedelta(minutes=4), "content": "最早"},
        {"created_at": now - timedelta(minutes=1), "content_type": "image", "content": "private filename"},
        {"created_at": now - timedelta(minutes=1), "session_id": "other-group", "content": "不应读到"},
        {"created_at": now, "content": "请求之后的新消息"},
    ])
    bundle = {tool.name: tool for tool in create_interaction_history_tools("group-1", None, upper_history_id=4)}
    first = await invoke(bundle["read_recent_history"], limit=2, since_minutes=10)
    assert [row["msg_id"] for row in first["data"]["messages"]] == [3, 1]
    assert first["data"]["messages"][0]["content"] == "[图片]"
    second = await invoke(bundle["read_recent_history"], limit=2, since_minutes=10, before_msg_id=first["data"]["next_before_msg_id"])
    assert [row["msg_id"] for row in second["data"]["messages"]] == [2]
    assert second["data"]["next_before_msg_id"] is None
    assert (await invoke(bundle["read_recent_history"], before_msg_id=4))["reason_code"] == "source_not_found"
    assert (await invoke(bundle["read_recent_history"], since_minutes=1))["data"]["messages"] == []


async def test_recent_history_result_budget_keeps_a_usable_cursor(history_db, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import interaction_tools

    await seed(history_db, [{"content": f"第{i}条" + "长正文" * 200} for i in range(12)])
    monkeypatch.setattr(interaction_tools, "RESULT_MAX_CHARS", 1700)
    recent = tools()["read_recent_history"]
    found = []
    cursor = 0
    while True:
        result = await invoke(recent, limit=12, before_msg_id=cursor)
        assert len(json.dumps(result, ensure_ascii=False)) <= 1700
        found.extend(item["msg_id"] for item in result["data"]["messages"])
        cursor = result["data"]["next_before_msg_id"]
        if cursor is None:
            break
    assert found == list(range(12, 0, -1))


@pytest.mark.parametrize("ascending", [True, False])
async def test_recent_history_seeks_to_time_and_pages_without_skipping(history_db, monkeypatch, ascending):
    from nonebot_plugin_ai_groupmate.agent import interaction_tools

    start = datetime.now().replace(hour=8, minute=0, second=0, microsecond=0)
    await seed(history_db, [
        {"created_at": start + timedelta(minutes=minute), "content": "测试历史" * 90}
        for minute in [-1, 0, 0, 5, 5, 20, 59, 60]
    ])
    monkeypatch.setattr(interaction_tools, "RESULT_MAX_CHARS", 1350)
    recent = tools()["read_recent_history"]
    args = dict(start_time="08:00", end_time=start.replace(hour=9).isoformat(), limit=50,
                order="oldest_first" if ascending else "newest_first")
    cursor_key = "after_msg_id" if ascending else "before_msg_id"
    seen = []
    for _ in range(8):
        data = (await invoke(recent, **args))["data"]
        page = data["messages"]
        seen.extend(row["msg_id"] for row in page)
        assert data["page_start"] == min(row["created_at"] for row in page)
        assert data["page_end"] == max(row["created_at"] for row in page)
        cursor = data["next_" + cursor_key]
        assert data["has_more"] == (cursor is not None)
        if cursor is None:
            break
        assert cursor == page[-1]["msg_id"]
        args[cursor_key] = cursor
    else:
        pytest.fail("Time-window pagination did not finish")
    assert seen == (list(range(2, 8)) if ascending else list(range(7, 1, -1)))
    empty = (await invoke(recent, start_time="00:00", end_time="01:00"))["data"]
    assert empty["messages"] == [] and not empty["has_more"]
    assert empty["page_start"] is None and empty["page_end"] is None
    for invalid in ({"start_time": "25:00"}, {"start_time": "10:00", "end_time": "09:00"},
                    {"order": "oldest_first", "before_msg_id": 2}):
        assert (await invoke(recent, **invalid))["reason_code"] == "invalid_query"


async def test_recent_history_reads_only_reachable_configured_groups(history_db):
    from nonebot_plugin_ai_groupmate.model import StructuredMessage
    from nonebot_plugin_ai_groupmate.agent.interaction_tools import create_interaction_history_tools

    now = datetime.now()
    await seed(history_db, [
        {"session_id": "group-1", "content": "当前群消息", "created_at": now - timedelta(minutes=2)},
        {"session_id": "group-2", "content": "目标群消息", "created_at": now - timedelta(minutes=1)},
        {"session_id": "group-3", "content": "无权读取", "created_at": now},
        {"session_id": "group-2", "content": "请求之后的消息", "created_at": now + timedelta(minutes=1)},
    ])
    async with history_db() as session:
        for index, (scope, platform, body, created_at) in enumerate([
            ("group", "OneBot V11", "目标群消息", now - timedelta(minutes=1)),
            ("private", "OneBot V11", "同号私聊不能读", now),
            ("group", "other", "其他平台不能读", now),
            ("group", "OneBot V11", "请求之后的消息", now + timedelta(minutes=1)),
            ("group", "OneBot V11", "更早的群消息", now - timedelta(minutes=3)),
        ], 1):
            session.add(StructuredMessage(id=index, platform=platform, scope=scope, session_id="group-2",
                platform_id=f"msg-{index}", sender_id="user", sender_name="用户", sender_kind="user", bot_id="bot",
                reply_to_id=None, parts=[{"type": "text", "text": body}], created_at=created_at))
        await session.commit()
    spaces = {"linked": ["group-1", "group-2"], "other": ["group-3", "group-4"]}
    reachable = AsyncMock(return_value={"group-1", "group-2"})
    recent = next(t for t in create_interaction_history_tools(
        "group-1", None, upper_history_id=1, platform="OneBot V11", configured_spaces=lambda: spaces,
        reachable_groups=reachable, allow_cross_group_history=True,
    ) if t.name == "read_recent_history")
    result = await invoke(recent, target_group_id="group-2", limit=1)
    assert result["data"]["scope"] == "linked_group"
    assert result["data"]["group_id"] == "group-2"
    assert [item["content"] for item in result["data"]["messages"]] == ["目标群消息"]
    page = await invoke(recent, target_group_id="group-2", limit=1, before_msg_id=result["data"]["next_before_msg_id"])
    assert [item["content"] for item in page["data"]["messages"]] == ["更早的群消息"]
    chronological = dict(target_group_id="group-2", order="oldest_first", limit=1,
                         start_time=(now - timedelta(minutes=3)).isoformat(), end_time=now.isoformat())
    first = (await invoke(recent, **chronological))["data"]
    assert [item["msg_id"] for item in first["messages"]] == [5]
    last = (await invoke(recent, **chronological, after_msg_id=first["next_after_msg_id"]))["data"]
    assert [item["msg_id"] for item in last["messages"]] == [1]
    assert not last["has_more"]
    assert (await invoke(recent, target_group_id="group-2", before_msg_id=2))["reason_code"] == "source_not_found"
    member_tool = next(t for t in create_interaction_history_tools(
        "group-1", None, linked_platform="OneBot V11", configured_spaces=lambda: spaces,
        reachable_groups=reachable, allow_cross_group_history=True,
    ) if t.name == "read_member_history")
    member_result = await invoke(member_tool, member="user", target_group_id="group-2")
    assert member_result["data"]["scope"] == "linked_group"
    assert [item["content"] for item in member_result["data"]["messages"]] == ["更早的群消息", "目标群消息"]
    context = await invoke(member_tool, target_group_id="group-2", anchor_platform_id="msg-1")
    assert context["data"]["source_message"]["content"] == "目标群消息"
    assert (await invoke(member_tool, member="user", target_group_id="group-3"))["reason_code"] == "group_not_allowed"
    assert (await invoke(recent, target_group_id="group-3"))["reason_code"] == "group_not_allowed"
    reachable.return_value = {"group-1"}
    assert (await invoke(recent, target_group_id="group-2"))["reason_code"] == "group_unavailable"
    async def revoked(_allowed):
        spaces.clear()
        return {"group-1", "group-2"}

    reachable.side_effect = revoked
    assert (await invoke(recent, target_group_id="group-2"))["reason_code"] == "group_not_allowed"
    spaces.clear()
    assert (await invoke(recent, target_group_id="group-2"))["reason_code"] == "group_not_allowed"


async def test_cross_group_interactions_use_scoped_structured_messages(history_db):
    from nonebot_plugin_ai_groupmate.model import StructuredMessage
    from nonebot_plugin_ai_groupmate.agent.interaction_tools import create_interaction_history_tools

    now = datetime.now() - timedelta(minutes=2)
    async with history_db() as session:
        for i in range(4):
            session.add(StructuredMessage(platform="OneBot V11", scope="private" if i == 3 else "group",
                session_id="group-2", platform_id=f"msg-{i}", sender_id=f"user-{i}", sender_name=f"用户{i}",
                sender_kind="user", bot_id="bot", reply_to_id=None, parts=[{"type": "text", "text": "大家一起重复这句测试内容"}],
                created_at=now + timedelta(seconds=i)))
        await session.commit()
    bundle = create_interaction_history_tools("group-1", None, linked_platform="OneBot V11",
        configured_spaces=lambda: {"friends": ["group-1", "group-2"]},
        reachable_groups=AsyncMock(return_value={"group-1", "group-2"}), allow_cross_group_history=True)
    tool = next(t for t in bundle if t.name == "search_group_interactions")
    result = await invoke(tool, target_group_id="group-2")
    assert result["data"]["scope"] == "linked_group"
    assert result["data"]["scanned_messages"] == 3
    assert result["data"]["events"][0]["participant_count"] == 3


async def test_discovers_interaction_without_evaluation_keyword_and_keeps_roles(history_db):
    await seed(
        history_db,
        [
            {"user_id": "1", "content": "我把袖子看成别的了"},
            {"user_id": "2", "content": "你这是想出幻觉了吧"},
            {"user_id": "1", "content": "你这是想出幻觉了吧"},
            {"user_id": "3", "content": "你这是想出幻觉了吧"},
            {"user_id": "bot-id", "content": "你这是想出幻觉了吧"},
            {"session_id": "other-group", "user_id": "9", "content": "你这是想出幻觉了吧"},
        ],
    )
    bundle = tools()
    result = await invoke(bundle["search_group_interactions"])
    event = result["data"]["events"][0]
    assert event["first_message"]["user_id"] == "2"
    assert event["participant_count"] == 3
    assert event["source_msg_ids"] == [2, 3, 4]
    context = await invoke(bundle["read_member_history"], anchor_msg_id=2)
    assert context["data"]["source_message"]["user_id"] == "2"
    assert context["data"]["source_message"]["content"] == "你这是想出幻觉了吧"
    assert context["data"]["messages"][0]["content"] == "我把袖子看成别的了"
    assert context["data"]["messages"][-1]["role"] == "bot"
    assert all(item["msg_id"] != 6 for item in context["data"]["messages"])
    assert (await invoke(bundle["read_member_history"], anchor_msg_id=6))["reason_code"] == "source_not_found"
    from nonebot_plugin_ai_groupmate.model import ChatHistory

    async with history_db() as session:
        assert await session.scalar(select(func.count()).select_from(ChatHistory)) == 6


async def test_names_are_resolved_by_id_and_ambiguous_names_are_not_merged(history_db):
    await seed(
        history_db,
        [
            {"user_id": "1", "user_name": "旧昵称", "content": "这个文档改到第九版了"},
            {"user_id": "1", "user_name": "小王", "content": "新版最终修改版还是要改"},
            {"user_id": "2", "user_name": "小王", "content": "另一个人的消息不能归过去"},
            {"session_id": "other-group", "user_id": "3", "user_name": "旧昵称"},
        ],
    )
    bundle = tools()
    ambiguous = await invoke(bundle["read_member_history"], member="小王")
    assert ambiguous["reason_code"] == "ambiguous_member"
    result = await invoke(bundle["read_member_history"], member="旧昵称", keyword="版")
    assert [item["user_id"] for item in result["data"]["messages"]] == ["1", "1"]
    assert {item["user_name"] for item in result["data"]["messages"]} == {"旧昵称", "小王"}


async def test_date_windows_pagination_and_result_budget(history_db, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import interaction_tools

    await seed(history_db, [{"user_id": "1", "content": f"第{i}条" + "长正文" * 200} for i in range(20)])
    monkeypatch.setattr(interaction_tools, "RESULT_MAX_CHARS", 2200)
    bundle = tools()
    first = await invoke(bundle["read_member_history"], member="1", limit=12, end_date="2026-07-09")
    second = await invoke(bundle["read_member_history"], member="1", limit=12, before_msg_id=first["data"]["next_before_msg_id"])
    assert first["data"]["messages"]
    assert second["data"]["messages"]
    assert {item["msg_id"] for item in first["data"]["messages"]}.isdisjoint(item["msg_id"] for item in second["data"]["messages"])
    assert all(item["content_truncated"] for item in first["data"]["messages"])
    assert len(json.dumps(first, ensure_ascii=False)) <= 2200
    invalid = await invoke(bundle["search_group_interactions"], start_date="2026-7-9")
    assert invalid["reason_code"] == "invalid_date"
    empty = await invoke(bundle["read_member_history"], member="1", start_date="2026-07-10")
    assert empty["data"]["messages"] == []


async def test_reliable_echo_identity_excludes_other_messages_from_same_bot(history_db):
    await seed(
        history_db,
        [
            {"content_type": "bot", "content": "id: p1\n机器人回执一"},
            {"user_id": "adapter-bot", "content": "id: p1\n机器人回执一"},
            {"content_type": "bot", "content": "id: p2\n机器人回执二"},
            {"user_id": "adapter-bot", "content": "id: p2\n机器人回执二"},
            {"user_id": "adapter-bot", "content": "这句会被多个人跟读呢"},
            {"user_id": "1", "content": "这句会被多个人跟读呢"},
            {"user_id": "2", "content": "这句会被多个人跟读呢"},
        ],
    )
    result = await invoke(tools()["search_group_interactions"])
    assert result["data"]["candidate_events"] == 0


async def test_expired_request_does_not_read_database(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import interaction_tools

    async def inactive(*_):
        return False

    def no_session():
        pytest.fail("expired request accessed the database")

    monkeypatch.setattr(interaction_tools, "is_request_active", inactive)
    monkeypatch.setattr(interaction_tools, "get_session", no_session)
    for tool in tools(request_id="expired").values():
        assert (await invoke(tool))["status"] == "skipped"


@pytest.mark.parametrize("mode", ["group", "private", "repeat", "reaction", "meme", "observation", "observation-linked", "signal"])
def test_history_tools_visible_on_first_group_turn_without_loading_a_skill(mode):
    """Exercise the production registration and first-turn tool selection."""
    from nonebot_plugin_ai_groupmate.agent import interaction_tools
    from nonebot_plugin_ai_groupmate.agent.graph import _active_tools
    from nonebot_plugin_ai_groupmate.brain.observations import configured_space

    source = Path(interaction_tools.__file__).with_name("__init__.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    create = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "create_chat_graph")
    nodes = []
    for node in create.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in {"base_agent_tools", "history_tools"} for target in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.If) and any(isinstance(child, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "base_agent_tools" for target in child.targets) for child in ast.walk(node)):
            nodes.append(node)
    env: dict[str, Any] = {node.id: SimpleNamespace(name=node.id) for statement in nodes for node in ast.walk(statement) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    env.update(
        is_private=mode == "private", proactive_meme_only=mode == "meme", proactive_reaction_only=mode == "reaction", proactive_observation=mode in {"observation", "observation-linked"},
        repeat_text="跟读" if mode == "repeat" else None, meme_similar_enabled=False, reaction_enabled=True,
        task_tools=[], contact_tools=[], web_image_tools=[], ordered_reply_tools=[], file_tools=[], file_delivery_tools=[], sound_tools=[], image_generation_tools=[], drawing_management_tools=[], custom_agent_tools=[], lazy_attachment_tools=[],
        create_explicit_memory_tools=lambda *_, **__: [], create_interaction_history_tools=interaction_tools.create_interaction_history_tools,
        create_platform_query_tool=lambda *_, **__: SimpleNamespace(name="query_platform"), member_snapshot=[], interface=None,
        create_scoped_history_search_tool=lambda *_, **__: SimpleNamespace(name="search_history_context"),
        session_id="group-1", request_id=None, bot_id="bot-id", configured_space=configured_space,
        plugin_config=SimpleNamespace(bot_name="miyuki", cross_group_spaces={"linked": ["group-1", "group-2"]} if mode == "observation-linked" else {}),
        get_bots=lambda: {"bot-id": object()}, str=str, tuple=tuple, set=set, max=max,
        user_id="1", history=[],
        plugin_data_dir=Path("unused-card-cache"), create_shared_card_tools=lambda *_, **__: [],
        current_input_batch=SimpleNamespace(get=lambda: ()),
        incoming_turn=SimpleNamespace(signal_only=True) if mode == "signal" else None,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), env)
    names = {tool.name for tool in _active_tools(env["base_agent_tools"], {}, [])}
    history_names = {"search_history_context", "search_group_interactions", "read_member_history", "read_recent_history"}
    assert names & history_names == (history_names if mode == "group" else set())
    assert ("query_platform" in names) == (mode == "group")
    if mode in {"observation", "observation-linked", "signal"}:
        assert names == {"reply_tool", "finish"}


def test_group_skill_exposes_interaction_guidance():
    from nonebot_plugin_ai_groupmate.agent import _build_builtin_agent_skills

    for private in (False, True):
        skills = _build_builtin_agent_skills(is_private=private, has_admin_permission=False, mute_tool_instruction="", meme_similar_enabled=False)
        skill = next(item for item in skills if item.name == "search_context_tools")
        assert isinstance(skill.prompt, str)
        assert ("search_group_interactions" in skill.prompt) == (not private)


async def test_member_history_compares_views_without_a_repeat_event(history_db):
    await seed(
        history_db,
        [
            {"user_id": "1", "user_name": "小王", "content": "游戏A的养成太费时间，暂时不推荐。", "created_at": datetime(2026, 7, 1)},
            {"user_id": "2", "user_name": "小李", "content": "游戏A可以一起玩，我觉得不错。", "created_at": datetime(2026, 7, 2)},
            {"user_id": "1", "user_name": "小王的新昵称", "content": "游戏A更新后省事了，现在愿意推荐。", "created_at": datetime(2026, 7, 9)},
        ],
    )
    bundle = tools()
    result = await invoke(bundle["read_member_history"], member="小王", keyword="游戏A")
    evidence = result["data"]["messages"]
    assert [row["msg_id"] for row in evidence] == [3, 1]
    assert all(row["user_id"] == "1" for row in evidence)
    assert "现在愿意推荐" in evidence[0]["content"]
    assert "暂时不推荐" in evidence[1]["content"]
    interactions = await invoke(bundle["search_group_interactions"])
    assert interactions["data"]["candidate_events"] == 0


async def test_interaction_pages_and_changed_date_window_do_not_skip_sources(history_db, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import interaction_tools

    rows = []
    for day in range(3):
        for user in range(3):
            rows.append({"user_id": str(user + 1), "content": f"第{day}天的独立互动原话", "created_at": datetime(2026, 7, 9 + day, 12, user)})
    await seed(history_db, rows)
    monkeypatch.setattr(interaction_tools, "RESULT_MAX_CHARS", 2200)
    bundle = tools()
    offset = 0
    ids = []
    while offset is not None:
        result = await invoke(bundle["search_group_interactions"], offset=offset, limit=8)
        ids.extend(event["first_message"]["msg_id"] for event in result["data"]["events"])
        offset = result["data"]["next_offset"]
        assert len(json.dumps(result, ensure_ascii=False)) <= 2200
    assert ids == [1, 4, 7]
    dated = await invoke(bundle["search_group_interactions"], start_date="2026-07-11", end_date="2026-07-11")
    assert dated["data"]["candidate_events"] == 1
    assert dated["data"]["events"][0]["source_msg_ids"] == [7, 8, 9]


async def test_context_budget_preserves_anchor_and_scan_bound_is_visible(history_db, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import interaction_tools

    await seed(history_db, [{"content": f"第{i}条" + "长正文" * 150} for i in range(20)])
    monkeypatch.setattr(interaction_tools, "RESULT_MAX_CHARS", 1700)
    bundle = tools()
    context = await invoke(bundle["read_member_history"], anchor_msg_id=10)
    assert context["data"]["context_truncated"]
    assert any(item["msg_id"] == 10 for item in context["data"]["messages"])
    assert len(json.dumps(context, ensure_ascii=False)) <= 1700
    monkeypatch.setattr(interaction_tools, "SCAN_LIMIT", 5)
    scan = await invoke(bundle["search_group_interactions"])
    assert scan["data"]["scan_truncated"]
    assert scan["data"]["scanned_messages"] == 5
