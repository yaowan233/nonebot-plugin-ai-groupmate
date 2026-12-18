import asyncio
from unittest.mock import Mock, AsyncMock, MagicMock

import pytest
from sqlalchemy.exc import DBAPIError


class CannotConnectNowError(Exception):
    sqlstate = "57P03"


class UndefinedTableError(Exception):
    sqlstate = "42P01"


def recovery_error():
    original = CannotConnectNowError("the database system is not yet accepting connections")
    translated = Exception(str(original))
    translated.__cause__ = original
    return DBAPIError(None, None, translated)


@pytest.fixture
def database(monkeypatch):
    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate import database_poll

    clock = Mock(return_value=100.0)
    log = Mock()
    session = MagicMock()
    probe = session.__aenter__.return_value.execute
    monkeypatch.setattr(plugin, "logger", log)
    monkeypatch.setattr(database_poll, "logger", log)
    monkeypatch.setattr(database_poll, "monotonic", clock)
    monkeypatch.setattr(database_poll, "get_session", lambda: session)
    monkeypatch.setattr(database_poll, "_recovery", database_poll.PollRecovery())
    return clock, log, probe


async def test_scheduled_poll_skips_recovery_without_reporting_a_migration_failure(monkeypatch, database):
    import nonebot_plugin_ai_groupmate as plugin

    clock, log, probe = database
    poll = AsyncMock(side_effect=recovery_error())
    monkeypatch.setattr(plugin, "poll_scheduled_tasks", poll)
    await plugin._poll_scheduled_tasks()
    poll.assert_awaited_once()
    log.warning.assert_called_once()
    probe.assert_not_awaited()
    clock.return_value += 1
    await plugin._poll_scheduled_tasks()
    poll.assert_awaited_once()
    log.exception.assert_not_called()
    log.error.assert_not_called()


@pytest.mark.parametrize("entry", ["_poll_scheduled_tasks", "_poll_drawing_jobs", "_backfill_history_index", "_poll_cross_group_tasks", "_poll_durable_group_queue"])
async def test_scans_share_pause_and_resume_after_one_probe(monkeypatch, database, entry):
    import nonebot_plugin_ai_groupmate as plugin
    from nonebot_plugin_ai_groupmate.brain import poll as cross_group

    clock, log, probe = database
    fail = AsyncMock(side_effect=CannotConnectNowError())
    monkeypatch.setattr(plugin, "poll_scheduled_tasks", fail)
    monkeypatch.setattr(plugin, "poll_drawing_jobs", fail)
    monkeypatch.setattr(plugin.plugin_config, "message_refactor_pilot_private", True)
    monkeypatch.setattr(plugin, "get_session", MagicMock())
    monkeypatch.setattr(plugin, "has_pending_backfill", fail)
    monkeypatch.setattr(plugin.plugin_config, "cross_group_spaces", [object()])
    monkeypatch.setattr(cross_group, "poll", fail)
    monkeypatch.setattr(plugin, "_init_durable_queue", fail)
    await getattr(plugin, entry)()
    await plugin._poll_scheduled_tasks()
    await plugin._poll_drawing_jobs()
    await plugin._poll_cross_group_tasks()
    await plugin._backfill_history_index()
    await plugin._poll_durable_group_queue()
    fail.assert_awaited_once()
    probe.assert_not_awaited()
    clock.return_value += 3
    fail.side_effect = None
    await plugin._poll_scheduled_tasks()
    await plugin._poll_drawing_jobs()
    assert fail.await_count == 3
    probe.assert_awaited_once()
    log.warning.assert_called_once()
    log.info.assert_called_once()
    log.exception.assert_not_called()


async def test_concurrent_scans_back_off_and_only_report_a_persistent_outage_once(monkeypatch, database):
    import nonebot_plugin_ai_groupmate as plugin

    clock, log, probe = database

    async def unavailable(*args):
        await asyncio.sleep(0)
        raise recovery_error()

    poll = AsyncMock(side_effect=unavailable)
    monkeypatch.setattr(plugin, "poll_scheduled_tasks", poll)
    monkeypatch.setattr(plugin, "poll_drawing_jobs", poll)
    probe.side_effect = unavailable
    for _ in range(60):
        await asyncio.gather(plugin._poll_scheduled_tasks(), plugin._poll_drawing_jobs())
        clock.return_value += 1
    assert poll.await_count == 2
    assert 1 < probe.await_count < 10
    log.warning.assert_called_once()
    log.error.assert_not_called()
    for _ in range(120):
        await plugin._poll_scheduled_tasks()
        clock.return_value += 1
    log.error.assert_called_once()
    log.exception.assert_not_called()


async def test_unrelated_probe_failure_is_reported_and_releases_gate(monkeypatch, database):
    import nonebot_plugin_ai_groupmate as plugin

    clock, log, probe = database
    poll = AsyncMock(side_effect=[recovery_error(), None])
    monkeypatch.setattr(plugin, "poll_scheduled_tasks", poll)
    await plugin._poll_scheduled_tasks()
    clock.return_value += 3
    probe.side_effect = [asyncio.CancelledError(), PermissionError()]
    with pytest.raises(asyncio.CancelledError):
        await plugin._poll_scheduled_tasks()
    await plugin._poll_scheduled_tasks()
    log.exception.assert_called_once()
    poll.assert_awaited_once()
    await plugin._poll_scheduled_tasks()
    assert poll.await_count == 2
    assert probe.await_count == 2


@pytest.mark.parametrize("error", [
    DBAPIError(None, None, Exception("the database system is not yet accepting connections")),
    DBAPIError(None, None, UndefinedTableError()),
    RuntimeError("57P03"),
])
async def test_unrelated_errors_are_still_reported_and_do_not_block_scans(monkeypatch, database, error):
    import nonebot_plugin_ai_groupmate as plugin

    _, log, probe = database
    poll = AsyncMock(side_effect=[error, None, asyncio.CancelledError()])
    monkeypatch.setattr(plugin, "poll_scheduled_tasks", poll)
    await plugin._poll_scheduled_tasks()
    log.exception.assert_called_once()
    await plugin._poll_scheduled_tasks()
    with pytest.raises(asyncio.CancelledError):
        await plugin._poll_scheduled_tasks()
    assert poll.await_count == 3
    probe.assert_not_awaited()
