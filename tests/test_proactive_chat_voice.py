"""Exercise both autonomous branches through the chat graph, including local jargon."""
import json
import time
from types import SimpleNamespace
from typing import cast
from datetime import datetime
from unittest.mock import AsyncMock

import pytest
from test_jargon_learning import message


@pytest.mark.parametrize("sharing", [False, True])
@pytest.mark.parametrize("enabled", [True, False])
async def test_autonomous_group_voice_uses_local_context_without_request_permissions(tmp_path, monkeypatch, sharing, enabled):
    from nonebot_plugin_orm import get_session
    from langchain_core.messages import AIMessage
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent.graph import COMPLETION_RULE
    from nonebot_plugin_ai_groupmate.agent.sharing import Line, Opening, current_opening
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note, Diary
    from nonebot_plugin_ai_groupmate.agent.jargon_learning import correct_jargon

    captured = {}

    class Model:
        def bind_tools(self, tools):
            captured["tools"] = {convert_to_openai_tool(t)["function"]["name"] for t in tools}
            return self

        async def ainvoke(self, messages, **kwargs):
            captured["system"] = "\n".join(m.text for m in messages if m.type == "system")
            captured["all"] = "\n".join(m.text for m in messages)
            captured["last"] = messages[-1].text
            return AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": "quiet"}])

    for name in ("get_user_relation_context", "get_recent_relations_context", "get_group_context"):
        monkeypatch.setattr(agent, name, AsyncMock(return_value=""))
    monkeypatch.setattr(agent, "load_group_style_context", AsyncMock(return_value="本群独有的语气样本"))
    monkeypatch.setattr(agent, "build_registered_agent_extensions", AsyncMock(return_value=([], [], [])))
    monkeypatch.setattr(agent, "_turn_chat_model", lambda *args: Model())
    monkeypatch.setattr(agent, "record_token_usage", AsyncMock())
    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(agent.plugin_config, "initiative_enabled", True)
    monkeypatch.setattr(agent.plugin_config, "group_jargon_learning_enabled", enabled)
    monkeypatch.setattr(agent.plugin_config, "initiative_bot_ids", ["autouser"])
    monkeypatch.setattr(agent.plugin_config, "personality_setting", "独特的个人偏好")
    root = tmp_path / "group_jargon"
    for room, term, meaning in [("group", "蓝票", "本群预约机位凭证"), ("other", "蓝票", "外群暗号"),
                                ("group", "粉票", "不相关的释义"), ("group", "绿票", "机器账号说的词"),
                                ("group", "红票", "只出现在网页里")]:
        await correct_jargon(root, room, term, meaning, user_id="a", source_quote=f"{term}就是{meaning}")
    history = [message(1, "visitor", "粉票", session_id="other"), message(2, "autouser", "绿票"),
               message(3, "bot", "粉票", content_type="bot"), message(4, "b", "蓝票发完没呀")]
    note = Note(at=int(time.time()), url="https://example.org", title="红票", detail="测试里的新闻",
                reaction="有点意外", interest="测试", share=True, next_idea="私人愿望")
    opening = Opening(Diary(tmp_path, "bot"), "group", "OneBot V11", note,
                      [Line(4, "b", "蓝票发完没呀", datetime.now(), False, False)], int(time.time()), 4, lambda: True)
    token = current_opening.set(opening if sharing else None)
    try:
        async with get_session() as db:
            await agent.choice_response_strategy(
                db, "group", None, history, "b", "B", bot_id="bot", proactive_observation=True,
                group_members=[SimpleNamespace(id="bot", role=SimpleNamespace(name="admin"))])
    finally:
        current_opening.reset(token)

    assert captured["tools"] == {"reply_user", "finish"}
    assert COMPLETION_RULE not in captured["all"]
    system = captured["system"]
    last = captured["last"]
    assert "【说话方式与相处分寸】" in system
    assert "【怎么决定接不接话】" in system
    assert "别硬编群黑话" in system
    assert "别用 emoji 和 Markdown" in system
    assert "独特的个人偏好" in system
    assert "没有委托人" in system
    assert "本群独有的语气样本" in last
    assert ("本群预约机位凭证" in last) is enabled
    assert "本群预约机位凭证" not in system
    assert "本群独有的语气样本" not in system
    for absent in ("外群暗号", "不相关的释义", "机器账号说的词", "只出现在网页里", "私人愿望", "有管群的权限",
                   "mute_user", "load_agent_skill", "search_web", "当前请求只要能用工具完成"):
        assert absent not in system + last
    assert ("测试里的新闻" in last) is sharing
    if sharing:
        assert "只说清看到什么" not in last
        assert "不引用" in last
        assert "meme_only" not in last
    else:
        assert "自然接上话" in last


@pytest.mark.parametrize("enabled", [True, False])
async def test_timing_reads_same_room_glossary_but_never_persists_it(monkeypatch, tmp_path, enabled):
    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent import sharing
    from nonebot_plugin_ai_groupmate.agent.curiosity import Note, Diary
    from nonebot_plugin_ai_groupmate.agent.jargon_learning import correct_jargon

    for term, meaning in [("蓝票", "本群预约机位凭证"), ("绿票", "另一个无关词")]:
        await correct_jargon(tmp_path / "group_jargon", "group", term, meaning, user_id="a", source_quote=f"{term}指{meaning}")
    monkeypatch.setattr(agent.plugin_config, "group_jargon_learning_enabled", enabled)
    when = int(time.time())
    lines = [sharing.Line(1, "human", "蓝票是不是刚发过", datetime.now(), True, False)]
    monkeypatch.setattr(sharing, "_room", AsyncMock(return_value=(lines, 1)))
    monkeypatch.setattr(sharing, "recent_feedback", AsyncMock(return_value=[]))
    note = Note(at=when, url="https://example.org", title="绿票", detail="一个测试", interest="机位",
                reaction="有意思", share=True)
    diary = Diary(tmp_path, "bot")
    await diary.edit(lambda state: state.notes.append(note))
    candidate = await sharing.match_room(diary, "group", "OneBot V11", now=when, book=await diary.read(), limit=2)
    assert candidate is not None
    judge = AsyncMock(return_value={"action": "wait"})
    await sharing.consider(candidate, judge)
    assert ("本群预约机位凭证" in str(judge.await_args)) is enabled
    assert "另一个无关词" not in str(judge.await_args)
    assert "jargon" not in candidate.data
    assert "本群预约机位凭证" not in (await diary.read()).model_dump_json()


async def test_observation_gate_uses_only_local_speech_and_preserves_cache_prefix(monkeypatch, tmp_path):
    from nonebot_plugin_uninfo import SceneType
    from langchain_core.messages import AIMessage

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent.turn_context import TurnHistoryResolver
    from nonebot_plugin_ai_groupmate.agent.jargon_learning import correct_jargon

    model = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content='{"intent":"skip","anchor":""}')))
    monkeypatch.setattr(agent, "get_gatekeeper_model", lambda: model)
    monkeypatch.setattr(plugin, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(plugin.plugin_config, "gatekeeper_provider", "flash")
    for term, meaning in [("蓝票", "本群预约机位凭证"), ("绿票", "只在旧话里")]:
        await correct_jargon(tmp_path / "group_jargon", "group", term, meaning, user_id="a", source_quote=f"{term}指{meaning}")
    rows = [message(1, "abc", "绿票"), *[message(i, "abc", "好嘞") for i in range(2, 16)], message(16, "abc", "蓝票发完了吗")]
    request = cast(plugin.ReplyRequest, SimpleNamespace(
        session=SimpleNamespace(scene=SimpleNamespace(id="group", type=SceneType.GROUP), self_id="bot"),
        user_id="__group__", user_name=None, bot_name="miyuki", is_continuous=False, input_batch=(),
        proactive_observation=True, proactive_meme_only=False, proactive_reaction_only=False,
    ))
    prompts = []
    for enabled in (False, True):
        monkeypatch.setattr(plugin.plugin_config, "group_jargon_learning_enabled", enabled)
        action, _ = await plugin._judge_turn(
            request, rows, rows[-1], TurnHistoryResolver(), None, event_text="", trigger_message_id=None,
            gate_row=None, invited=False, one_to_one=False, autonomous=True, continuation_of=None, pilot_trace=None,
        )
        assert action == "skip"
        system, data = model.ainvoke.await_args.args[0]
        payload = json.loads(data.content)
        assert ("本群预约机位凭证" in payload.get("jargon", "")) is enabled
        assert "只在旧话里" not in data.content
        prompts.append((system.content, payload["recent_messages"]))
    assert prompts[0] == prompts[1]
