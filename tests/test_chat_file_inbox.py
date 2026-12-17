import json

import pytest
from test_chat_files import incoming as incoming
from test_file_tools import toolset, workspace


@pytest.mark.asyncio
async def test_listing_does_not_download_and_read_fetches_only_selected_file(tmp_path, incoming):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    _, bot, event, download = incoming
    store = workspace(tmp_path)
    inbox = ChatFileInbox(store)
    selected = inbox.register(File(id="requested", name="requested.csv"), message_id="1", index=0, group_id="group")
    other = inbox.register(File(id="unrelated", name="unrelated.csv"), message_id="2", index=0, group_id="group")
    tools = toolset(tmp_path, bot=bot, event=event)
    result = json.loads(await tools["list_files"].ainvoke({}))
    assert {item["file_id"] for item in result["data"]["files"]} == {selected.file_id, other.file_id}
    assert all(item["state"] == "received" for item in result["data"]["files"])
    assert store.list() == []
    download.assert_not_awaited()
    bot.call_api.assert_not_awaited()

    read = json.loads(await tools["read_file"].ainvoke({"file_id": selected.file_id}))
    assert read["reason_code"] == "file_read"
    assert len(store.list()) == 1
    assert store.list()[0].name == "requested.csv"
    bot.call_api.assert_awaited_once_with("get_group_file_url", file_id="requested", group_id="group")
    download.assert_awaited_once()
    assert read["data"]["file_id"] != selected.file_id

    # Both the returned saved ID and the received ID remain valid, without
    # downloading again; listing also suppresses the duplicate descriptor.
    await tools["read_file"].ainvoke({"file_id": selected.file_id})
    await tools["read_file"].ainvoke({"file_id": read["data"]["file_id"]})
    listed = json.loads(await tools["list_files"].ainvoke({}))["data"]["files"]
    assert len(listed) == 2
    assert {item["state"] for item in listed} == {"received", "saved"}
    download.assert_awaited_once()


@pytest.mark.parametrize("by_alias", [False, True])
async def test_first_reader_does_not_own_another_members_upload_or_leave_a_download_alias(tmp_path, incoming, by_alias):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    _, bot, event, download = incoming
    file = File(id="real-upload", name="table.csv")
    source = ChatFileInbox(workspace(tmp_path)).register(file, message_id="100", index=0, group_id="group")
    reader = toolset(tmp_path, user_id="second", bot_id="peer", bot=bot, event=event)
    item, = json.loads(await reader["list_files"].ainvoke({}))["data"]["files"]
    assert not item["can_delete"]
    assert not json.loads(await reader["delete_file"].ainvoke({"file_id": source.file_id}))["ok"]
    download.assert_not_awaited()
    read = json.loads(await reader["read_file"].ainvoke({"file_id": source.file_id}))
    saved = read["data"]["file_id"]
    assert "owner_key" not in read["data"]
    assert not json.loads(await reader["delete_file"].ainvoke({"file_id": saved}))["ok"]
    uploader = toolset(tmp_path, bot_id="peer", bot=bot, event=event)
    deleted = json.loads(await uploader["delete_file"].ainvoke({"file_id": source.file_id if by_alias else saved}))
    assert deleted["ok"]
    assert deleted["data"]["freed_bytes"] > 0
    assert not json.loads(await reader["list_files"].ainvoke({}))["data"]["files"]
    assert not json.loads(await reader["read_file"].ainvoke({"file_id": source.file_id}))["ok"]
    download.assert_awaited_once()


async def test_delete_while_another_member_downloads_cannot_resurrect_file(tmp_path, incoming):
    import asyncio

    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    _, bot, event, download = incoming
    store = workspace(tmp_path)
    inbox = ChatFileInbox(store)
    item = inbox.register(File(id="upload"), message_id="1", index=0, group_id="group")
    started, resume = asyncio.Event(), asyncio.Event()

    async def delayed(url):
        started.set()
        await resume.wait()
        return download.return_value

    download.side_effect = delayed
    reader = toolset(tmp_path, user_id="other", bot=bot, event=event)
    active = asyncio.create_task(reader["read_file"].ainvoke({"file_id": item.file_id}))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert json.loads(await toolset(tmp_path)["delete_file"].ainvoke({"file_id": item.file_id}))["ok"]
    finally:
        resume.set()
    assert not json.loads(await active)["ok"]
    assert store.list() == inbox.list() == []


async def test_delete_pending_upload_never_fetches_it(tmp_path, incoming):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    _, bot, event, download = incoming
    source = ChatFileInbox(workspace(tmp_path)).register(File(id="pending"), message_id="101", index=0, group_id="group")
    tools = toolset(tmp_path, bot=bot, event=event)
    result = json.loads(await tools["delete_file"].ainvoke({"file_id": source.file_id}))
    assert result["ok"]
    assert result["data"]["freed_bytes"] == 0
    assert not json.loads(await tools["list_files"].ainvoke({}))["data"]["files"]
    bot.call_api.assert_not_awaited()
    download.assert_not_awaited()


@pytest.mark.asyncio
async def test_requested_download_failure_can_be_retried_without_new_upload(tmp_path, incoming):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    module, bot, event, download = incoming
    item = ChatFileInbox(workspace(tmp_path)).register(File(id="native", name="table.csv"), message_id="1", index=0, group_id=None)
    tools = toolset(tmp_path, bot=bot, event=event)
    download.side_effect = [module.FileTaskError("download_failed", "下载失败"), download.return_value]
    failed = json.loads(await tools["read_file"].ainvoke({"file_id": item.file_id}))
    assert failed["reason_code"] == "download_failed"
    assert workspace(tmp_path).list() == []
    retried = json.loads(await tools["read_file"].ainvoke({"file_id": item.file_id}))
    assert retried["reason_code"] == "file_read"
    assert len(workspace(tmp_path).list()) == 1


@pytest.mark.asyncio
async def test_expired_request_does_not_download_registered_file(tmp_path, incoming, monkeypatch):
    from unittest.mock import AsyncMock

    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent import file_tools
    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    _, bot, event, download = incoming
    item = ChatFileInbox(workspace(tmp_path)).register(File(id="native"), message_id="1", index=0, group_id=None)
    monkeypatch.setattr(file_tools, "is_request_active", AsyncMock(return_value=False))
    tools = toolset(tmp_path, bot=bot, event=event, request_id="expired")
    for name, args in (("read_file", {"file_id": item.file_id}), ("send_file", {"file_id": item.file_id}), ("list_files", {}),
                       ("delete_file", {"file_id": item.file_id}),
                       ("summarize_table", {"file_id": item.file_id, "group_by": [], "value_columns": []})):
        result = json.loads(await tools[name].ainvoke(args))
        assert result["reason_code"] == "request_expired"
    download.assert_not_awaited()
    bot.call_api.assert_not_awaited()


@pytest.mark.parametrize("peers", [[], ["peer"]])
def test_deleting_an_upload_seen_by_two_legacy_bots_does_not_restore_it_next_turn(tmp_path, monkeypatch, peers):
    import hashlib

    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent import chat_file_inbox as module
    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    inbox = ChatFileInbox(workspace(tmp_path))
    item = inbox.register(File(id="both", name="shared.csv"), message_id="event", index=0, group_id="group")
    path = inbox.directory / (item.file_id + ".json")
    record = json.loads(path.read_text(encoding="utf-8"))
    record.pop("owner_key")
    path.unlink()
    for bot in ("bot", "peer"):
        scope = hashlib.sha256(json.dumps([bot, "group", "user", False]).encode()).hexdigest()
        old = tmp_path / "_incoming" / scope
        old.mkdir()
        (old / path.name).write_text(json.dumps(record))

    previous = ChatFileInbox(workspace(tmp_path, peer_bot_ids=peers))
    assert [r.file_id for r in previous.list()] == [item.file_id]
    assert previous.delete([item.file_id]) == 0
    following = ChatFileInbox(workspace(tmp_path, bot_id="peer", peer_bot_ids=["bot"]))
    assert following.list() == []
    assert path.stat().st_size == 0
    fresh = following.register(File(id="both", name="shared.csv"), message_id="new", index=0, group_id="group")
    assert following.get(item.file_id) == fresh
    following.delete([fresh.file_id])
    monkeypatch.setattr(module.time, "time", lambda: fresh.received_at + module.FILE_TTL_SECONDS + 10)
    module.cleanup_chat_file_inbox(tmp_path)
    assert not path.exists()


def test_duplicate_notice_keeps_ownership_and_accepts_missing_url_from_same_upload(tmp_path):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    author = workspace(tmp_path)
    inbox = ChatFileInbox(author)
    original = inbox.register(File(id="native", name="table.csv"), message_id="1", index=0, group_id="group")
    peer = ChatFileInbox(workspace(tmp_path, user_id="other"))
    file = File(id="native", name="table.csv", url="https://cdn.example.org/table.csv")
    assert peer.register(file, message_id="2", index=0, group_id="group") == original
    enriched = inbox.register(file, message_id="3", index=0, group_id="group")
    assert enriched.url == file.url
    assert enriched.owner_key == author.owner_key
    assert enriched.received_at == original.received_at
    assert inbox.list() == [enriched]


def test_descriptor_persistence_isolation_and_expiry(tmp_path, monkeypatch):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent import chat_file_inbox as module

    store = workspace(tmp_path)
    inbox = module.ChatFileInbox(store)
    item = inbox.register(File(id="native", name="../../table.csv"), message_id="1", index=0, group_id="group")
    assert store.list() == []
    assert module.ChatFileInbox(workspace(tmp_path)).get(item.file_id).name == "table.csv"
    assert not any(path.name == "data" for path in tmp_path.rglob("*"))
    assert module.ChatFileInbox(workspace(tmp_path, user_id="other", bot_id="other")).get(item.file_id) == item
    for scope in ({"session_id": "other"}, {"is_private": True}):
        other = module.ChatFileInbox(workspace(tmp_path, **scope))
        assert other.list() == []
        with pytest.raises(module.FileTaskError):
            other.get(item.file_id)
    monkeypatch.setattr(module.time, "time", lambda: item.received_at + module.FILE_TTL_SECONDS + 1)
    assert inbox.list() == []
    module.cleanup_chat_file_inbox(tmp_path)
    assert list(inbox.directory.glob("*.json")) == []


def test_descriptor_limits_and_large_files_do_not_store_originals(tmp_path, monkeypatch):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent import chat_file_inbox as module

    monkeypatch.setattr(module, "MAX_INBOX_FILES", 2)
    monkeypatch.setattr(module, "MAX_INBOX_ENTRIES", 3)
    inbox = module.ChatFileInbox(workspace(tmp_path))
    for i in range(3):
        inbox.register(File(id=str(i)), message_id=str(i), index=0, group_id=None)
    assert {item.platform_id for item in inbox.list()} == {"1", "2"}
    other = module.ChatFileInbox(workspace(tmp_path, session_id="other"))
    for i in range(2):
        other.register(File(id=str(i)), message_id=str(i), index=0, group_id=None)
    assert len(inbox.list()) + len(other.list()) == 3
    with pytest.raises(module.FileTaskError, match="10 MiB"):
        inbox.register(File(id="large"), message_id="large", index=0, group_id=None, metadata={"size": module.MAX_FILE_BYTES + 1})
    assert workspace(tmp_path).list() == []


@pytest.mark.asyncio
async def test_summary_materializes_only_selected_registered_attachment(tmp_path, incoming):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    _, bot, event, download = incoming
    inbox = ChatFileInbox(workspace(tmp_path))
    selected = inbox.register(File(id="requested", name="table.csv"), message_id="1", index=0, group_id=None)
    inbox.register(File(id="unrelated", name="other.csv"), message_id="2", index=0, group_id=None)
    result = json.loads(await toolset(tmp_path, bot=bot, event=event)["summarize_table"].ainvoke({"file_id": selected.file_id, "group_by": ["region"], "value_columns": ["amount"]}))
    assert result["data"]["preview"] == [["A", 5], ["B", 4]]
    assert {item.name for item in workspace(tmp_path).list()} == {"table.csv", "table_summary.xlsx"}
    download.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("group_id", [None, "10001"])
@pytest.mark.parametrize("url_field", ["", None, "missing"])
async def test_onebot_attachment_empty_url_uses_protocol_download_url(tmp_path, incoming, group_id, url_field):
    from nonebot_plugin_alconna import File, UniMessage
    from nonebot.adapters.onebot.v11 import Message, MessageSegment

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    module, bot, event, download = incoming
    data = {"file": "报表.txt", "file_id": "platform-file-id", "path": "", "file_size": 29253}
    if url_field != "missing":
        data["url"] = url_field
    native = Message(MessageSegment("file", data))
    file = list(UniMessage.of(native, adapter="OneBot V11").include(File))[0]
    downloaded = download.return_value

    async def resolve_only_actual_url(url):
        if url != "https://cdn.example.org/table.csv":
            raise module.FileTaskError("download_failed", "文件名被误当作下载域名。")
        return downloaded

    download.side_effect = resolve_only_actual_url
    item = ChatFileInbox(workspace(tmp_path)).register(file, message_id="1", index=0, group_id=group_id)
    assert item.url == ""
    result = json.loads(await toolset(tmp_path, bot=bot, event=event)["read_file"].ainvoke({"file_id": item.file_id}))
    assert result["reason_code"] == "file_read"
    if group_id is None:
        bot.call_api.assert_awaited_once_with("get_private_file_url", file_id="platform-file-id")
    else:
        bot.call_api.assert_awaited_once_with("get_group_file_url", file_id="platform-file-id", group_id=group_id)
    download.assert_awaited_once_with("https://cdn.example.org/table.csv")


@pytest.mark.asyncio
async def test_legacy_descriptor_with_filename_url_can_be_read_without_reupload(tmp_path, incoming):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    _, bot, event, download = incoming
    inbox = ChatFileInbox(workspace(tmp_path))
    item = inbox.register(File(id="native", name="报表.txt"), message_id="1", index=0, group_id=None)
    path = inbox._path(item.file_id)
    old = json.loads(path.read_text(encoding="utf-8"))
    old.pop("url_from_message")
    old["url"] = "https://报表.txt"
    path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    result = json.loads(await toolset(tmp_path, bot=bot, event=event)["read_file"].ainvoke({"file_id": item.file_id}))
    assert result["reason_code"] == "file_read"
    bot.call_api.assert_awaited_once_with("get_private_file_url", file_id="native")
    download.assert_awaited_once_with("https://cdn.example.org/table.csv")


@pytest.mark.asyncio
async def test_explicit_url_equal_to_filename_is_preserved(tmp_path, incoming, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from nonebot_plugin_alconna import File, UniMessage
    from nonebot.adapters.onebot.v11 import Message, MessageSegment

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    _, bot, event, download = incoming
    native = Message(MessageSegment("file", {"file": "example.zip", "url": "https://example.zip", "file_id": "native"}))
    file = list(UniMessage.of(native, adapter="OneBot V11").include(File))[0]
    item = ChatFileInbox(workspace(tmp_path)).register(file, message_id="1", index=0, group_id=None)
    assert item.url_from_message
    monkeypatch.setattr(UniMessage, "send", AsyncMock(return_value=SimpleNamespace(msg_ids=[{"message_id": "1"}])))
    result = json.loads(await toolset(tmp_path, bot=bot, event=event)["send_file"].ainvoke({"file_id": item.file_id}))
    assert result["reason_code"] == "file_sent"
    download.assert_awaited_once_with("https://example.zip")
    bot.call_api.assert_not_awaited()
