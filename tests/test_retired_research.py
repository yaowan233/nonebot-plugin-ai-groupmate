"""Upgrading a database must neither resume old projects nor erase their work."""

from datetime import timedelta
from unittest.mock import AsyncMock


async def test_legacy_projects_never_queue_or_reappear_in_chat(monkeypatch):
    from nonebot_plugin_orm import get_session

    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.model import Initiative
    from nonebot_plugin_ai_groupmate.observation import ObservationSchedule
    from nonebot_plugin_ai_groupmate.agent.initiative import stop_wishes, prune_initiatives, prepare_initiative

    now = plugin.utcnow()
    key = ("retired-bot", "retired-room")
    legacy = {
        "旧计划": {"project": {"editions": [{"work": "原稿"}]}},
        "旧投递": {"share": "待发", "share_at": now},
        "旧评审": {"share_review": {"snapshot": "暂缓"}},
        "旧唤醒": {"signals": ["关键词"]},
        "旧计时": {"wake_at": now},
        "私下回看": {"wake_reason": "explore_time", "wake_at": now},
        "无来源": {"kind": "view", "wake_reason": "spent", "sources": []},
        "已过期": {"project": {"editions": []}, "expires_at": now - timedelta(days=1)},
    }
    defaults = {
        "bot_id": key[0], "session_id": key[1], "revision": "old", "kind": "wish",
        "thought": "不会进新提示", "sources": [1], "signals": [], "wake_reason": "time",
        "updated_at": now, "expires_at": now + timedelta(days=7),
    }
    async with get_session() as db:
        for name, fields in legacy.items():
            db.add(Initiative(title=name, **(defaults | fields)))
        await db.commit()
    queue = AsyncMock()
    monkeypatch.setattr(plugin, "_queue_group_reply_request", queue)
    monkeypatch.setattr(plugin, "_observation_schedule", ObservationSchedule())
    monkeypatch.setattr(plugin, "get_bots", lambda: {key[0]: object()})
    await plugin._occasionally_observe_groups()
    queue.assert_not_awaited()
    metadata, prompt = await prepare_initiative(*key, [], request_id=None, bot_name="Bot")
    assert "不会进新提示" not in prompt
    await metadata.on_complete({"kind": "drop", "title": "旧计划"})
    await stop_wishes(key)
    await prune_initiatives()
    async with get_session() as db:
        for title in legacy:
            old = await db.get(Initiative, (*key, title))
            assert old is not None
            assert old.revision == "old"
        project = await db.get(Initiative, (*key, "旧计划"))
        assert project is not None
        assert project.project is not None
        assert project.project["editions"][0]["work"] == "原稿"


async def test_no_research_jobs_config_or_model_actions():
    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.initiative import prepare_initiative

    jobs = {job.id for job in plugin.scheduler.get_jobs()}
    assert "ai_groupmate_observe_groups" in jobs
    assert jobs.isdisjoint({"ai_groupmate_public_discovery", "ai_groupmate_public_browse", "ai_groupmate_response_reviews"})
    config = ScopedConfig.model_validate({"initiative_discovery_web_enabled": True, "creative_audio_input_enabled": True})
    assert "creative_audio_input_enabled" not in config.model_dump()
    assert not any(key.startswith("initiative_discovery") for key in config.model_dump())
    metadata, _ = await prepare_initiative("b", "no-research", [], request_id=None, bot_name="Bot")
    assert set(metadata.schema["properties"]).isdisjoint(
        {"next_step", "share", "moment", "revisit", "signals", "after_minutes", "share_after_minutes"}
    )
