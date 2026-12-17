import os
from pathlib import Path


def test_orm_data_directory_is_isolated_per_test_process():
    import nonebot_plugin_orm

    configured_data_dir = os.environ.get("LOCALSTORE_DATA_DIR")

    assert configured_data_dir is not None
    assert nonebot_plugin_orm._data_dir.parent == Path(configured_data_dir)
    assert str(os.getpid()) in Path(configured_data_dir).parts


def test_background_scheduler_does_not_start_during_tests():
    from nonebot_plugin_apscheduler import scheduler, plugin_config

    assert plugin_config.apscheduler_autostart is False
    assert scheduler.running is False


def test_vector_store_is_not_inherited_from_the_development_environment():
    import nonebot_plugin_ai_groupmate as plugin

    assert not plugin.plugin_config.qdrant_uri
    assert plugin._rag_backfill_task is None


def test_agent_services_do_not_inherit_live_keys_or_print_them_in_failures():
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.runtime_config import SECRET_FIELDS, get_environment_config

    # Startup can generate a fresh encryption key under the private test directory.
    initial = get_environment_config()
    populated = {field for field in SECRET_FIELDS if getattr(initial, field)}
    assert not populated
    sample = ScopedConfig.model_validate(dict.fromkeys(SECRET_FIELDS, "test-only-private-value"))
    assert "test-only-private-value" not in repr(sample)
    assert "test-only-private-value" not in str(sample)
