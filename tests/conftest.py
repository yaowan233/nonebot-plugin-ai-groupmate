import os
import shutil
import tempfile
from pathlib import Path
from collections.abc import AsyncGenerator

_TEST_LOCALSTORE_ROOT = Path(
    tempfile.mkdtemp(prefix="nonebot-plugin-ai-groupmate-tests-")
).resolve()
_TEST_PROCESS_ROOT = _TEST_LOCALSTORE_ROOT / str(os.getpid())
_TEST_PROCESS_ROOT.mkdir(parents=True, exist_ok=True)

os.environ["ENVIRONMENT"] = "test"
os.environ["DRIVER"] = "~none"
# Tests invoke jobs explicitly; background scheduling races with monkeypatched resources.
os.environ["APSCHEDULER_AUTOSTART"] = "false"
# The startup backfill uses asyncio directly, independently of APScheduler.
# Never inherit a developer's live vector store from the project .env.
os.environ["AI_GROUPMATE__QDRANT_URI"] = ""
# NoneBot also reads the developer's .env under pytest. Tests supply their own
# placeholder keys explicitly, including for agent-initiated web lookups.
for _secret in (
    "USAGE_WEBUI_TOKEN", "GROUP_API_RELAY_REGISTRATION_TOKEN", "GROUP_API_LOCAL_ENCRYPTION_KEY",
    "AGENT_EXECUTION_TOKEN", "TAVILY_API_KEY", "OPENAI_SEARCH_API_KEY", "DEEPSEEK_SEARCH_API_KEY", "DEEPSEEK_TTS_API_KEY",
    "LLM_API_KEY", "CHAT_API_KEY", "IMAGE_GENERATION_API_KEY", "VERTEX_API_KEY",
    "SERPAPI_API_KEY", "DECISIONS_API_KEY", "FLASH_API_KEY", "SUMMARY_API_KEY", "TAGGING_API_KEY",
    "VISION_API_KEY", "QWEN_TOKEN", "QDRANT_API_KEY", "EMBEDDING_API_KEY", "RERANK_API_KEY",
    "GOOGLE_WEB_DETECTION_CREDENTIALS_PATH", "VERTEX_CREDENTIALS_PATH",
):
    os.environ[f"AI_GROUPMATE__{_secret}"] = ""
os.environ["LOCALSTORE_CACHE_DIR"] = str(_TEST_PROCESS_ROOT / "cache")
os.environ["LOCALSTORE_CONFIG_DIR"] = str(_TEST_PROCESS_ROOT / "config")
os.environ["LOCALSTORE_DATA_DIR"] = str(_TEST_PROCESS_ROOT / "data")
os.environ["SQLALCHEMY_DATABASE_URL"] = f"sqlite+aiosqlite:///{(_TEST_PROCESS_ROOT / 'tests.sqlite3').as_posix()}"
os.environ["ALEMBIC_STARTUP_CHECK"] = "false"

import pytest
import nonebot
from pytest_asyncio import is_async_test
from nonebot.adapters.onebot.v11 import Adapter as OnebotV11Adapter


@pytest.fixture
def benign_drawing_reviewer(monkeypatch):
    """Use an offline vision model for drawing transport and queue tests."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from langchain_core.messages import AIMessage

    from nonebot_plugin_ai_groupmate import agent

    model = SimpleNamespace(ainvoke=AsyncMock(return_value=AIMessage(content="PASS")))
    monkeypatch.setattr(agent, "get_chat_model", lambda: model)
    return model


def pytest_collection_modifyitems(items: list[pytest.Item]):
    pytest_asyncio_tests = (item for item in items if is_async_test(item))
    session_scope_marker = pytest.mark.asyncio(loop_scope="session")
    for async_test in pytest_asyncio_tests:
        async_test.add_marker(session_scope_marker, append=False)


@pytest.fixture(scope="session", autouse=True)
async def after_nonebot_init(after_nonebot_init: None) -> AsyncGenerator[None, None]:
    try:
        driver = nonebot.get_driver()
        driver.register_adapter(OnebotV11Adapter)
        nonebot.load_plugin("nonebot_plugin_ai_groupmate")

        from nonebot_plugin_orm import init_orm

        await init_orm()

        import nonebot_plugin_orm

        for bind, engine in nonebot_plugin_orm._engines.items():
            metadata = nonebot_plugin_orm._metadatas.get(bind)
            if metadata is not None:
                async with engine.begin() as conn:
                    await conn.run_sync(metadata.create_all)

        yield
    finally:
        shutil.rmtree(_TEST_LOCALSTORE_ROOT, ignore_errors=True)
