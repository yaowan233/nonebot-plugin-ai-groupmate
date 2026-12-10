import json
from datetime import datetime


async def test_chat_stats_return_only_requested_facts_from_this_group():
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent.profile_tools import create_chat_stats_tool
    from nonebot_plugin_ai_groupmate.model import ChatHistory

    year = datetime.now().year
    async with get_session() as session:
        for group, user, when, content in [
            ("stats-a", "one", year, "摄影 摄影"),
            ("stats-a", "two", year, "其他群友"),
            ("stats-b", "one", year, "另一个群"),
            ("stats-a", "one", year - 1, "去年的消息"),
        ]:
            session.add(ChatHistory(
                session_id=group, user_id=user, user_name=user, content_type="text",
                content=content, created_at=datetime(when, 1, 1, 9),
            ))
        await session.flush()
        tool = create_chat_stats_tool(session, "stats-a", None, "one", stop_words=[])

        async def query(section):
            result = json.loads(await tool.ainvoke({"section": section}))
            assert result["ok"]
            return result["data"]

        assert await query("activity") == {
            "year": year, "message_count": 1, "most_active_hour": 9,
        }
        topics = await query("topics")
        assert topics == {
            "year": year,
            "frequent_words": [{"word": "摄影", "count": 2}],
            "message_samples": ["摄影 摄影"],
        }
        rankings = (await query("rankings"))["rankings"]
        assert rankings["messages"] == [
            {"name": "one", "count": 1}, {"name": "two", "count": 1},
        ]
        assert (await query("overview"))["message_samples"] == topics["message_samples"]
