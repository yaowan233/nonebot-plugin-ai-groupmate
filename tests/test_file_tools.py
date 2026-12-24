import io
import os
import json
import zipfile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openpyxl import Workbook, load_workbook


def workspace(tmp_path, **overrides):
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileWorkspace

    return FileWorkspace(tmp_path, **{"session_id": "group", "user_id": "user", "bot_id": "bot", "is_private": False, **overrides})


def toolset(tmp_path, **overrides):
    from nonebot_plugin_alconna import Target

    from nonebot_plugin_ai_groupmate.agent.file_tools import create_file_tools

    request_id = overrides.pop("request_id", None)
    session = SimpleNamespace(commit=AsyncMock(), add=lambda row: None)
    session_id = overrides.pop("session_id", "group")
    kwargs = {"root": tmp_path, "user_id": "user", "bot_id": "bot", "is_private": False, "bot_name": "bot", "send_target": Target(session_id)}
    kwargs.update(overrides)
    return {item.name: item for item in create_file_tools(session, session_id, request_id, **kwargs)}


async def test_group_members_can_revise_each_others_files_across_bot_switches(tmp_path):
    author = toolset(tmp_path, user_id="author")
    editor = toolset(tmp_path, user_id="editor", bot_id="second")
    draft = json.loads(await author["create_file"].ainvoke({"filename": "note.txt", "content": "draft"}))["data"]
    listing = json.loads(await editor["list_files"].ainvoke({}))["data"]["files"]
    assert [row["file_id"] for row in listing] == [draft["file_id"]]
    read = json.loads(await editor["read_file"].ainvoke({"file_id": draft["file_id"]}))
    assert read["data"]["text"] == "draft"
    updated = json.loads(await editor["create_file"].ainvoke({"filename": "note.txt", "content": "revised"}))["data"]
    assert updated["file_id"] != draft["file_id"]
    result = json.loads(await author["read_file"].ainvoke({"file_id": updated["file_id"]}))
    assert result["data"]["text"] == "revised"
    for foreign in (toolset(tmp_path, session_id="other"), toolset(tmp_path, is_private=True, user_id="author")):
        assert not json.loads(await foreign["list_files"].ainvoke({}))["data"]["files"]
        assert not json.loads(await foreign["read_file"].ainvoke({"file_id": draft["file_id"]}))["ok"]


async def test_full_group_workspace_can_delete_own_file_and_retry_without_overwriting_others(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import plugin_config

    monkeypatch.setattr(plugin_config, "agent_workspace_group_files", 2)
    alice = toolset(tmp_path, user_id="alice")
    bob = toolset(tmp_path, user_id="bob")
    first = json.loads(await alice["create_file"].ainvoke({"filename": "report.txt", "content": "draft"}))["data"]
    second = json.loads(await bob["create_file"].ainvoke({"filename": "report.txt", "content": "other"}))["data"]
    alice = toolset(tmp_path, user_id="alice", bot_id="second")
    new = {"filename": "report.txt", "content": "final"}
    full = json.loads(await alice["create_file"].ainvoke(new))
    assert full["reason_code"] == "workspace_full"
    assert "delete_file" in full["message"]
    listed = json.loads(await alice["list_files"].ainvoke({}))["data"]
    assert listed["usage"]["remaining_files"] == 0
    assert listed["usage"]["used_bytes"] == 10
    assert {r["file_id"]: r["can_delete"] for r in listed["files"]} == {first["file_id"]: True, second["file_id"]: False}
    denied = json.loads(await alice["delete_file"].ainvoke({"file_id": second["file_id"]}))
    assert denied["reason_code"] == "delete_forbidden"
    deleted = json.loads(await alice["delete_file"].ainvoke({"file_id": first["file_id"]}))
    assert deleted["data"]["freed_bytes"] == 5
    assert deleted["data"]["usage"]["remaining_files"] == 1
    assert not json.loads(await alice["read_file"].ainvoke({"file_id": first["file_id"]}))["ok"]
    assert json.loads(await alice["create_file"].ainvoke(new))["ok"]
    assert json.loads(await bob["read_file"].ainvoke({"file_id": second["file_id"]}))["data"]["text"] == "other"


async def test_find_old_own_files_and_preflight_all_permissions_before_cleanup(tmp_path):
    alice = workspace(tmp_path, user_id="alice")
    first = alice.save(b"a", "draft.txt")
    second = alice.save(b"bb", "draft.txt")
    others = [workspace(tmp_path).save(b"other", "draft.txt") for _ in range(11)]
    tools = toolset(tmp_path, user_id="alice")
    own = json.loads(await tools["list_files"].ainvoke({"mine_only": True, "order": "oldest"}))["data"]
    assert [r["file_id"] for r in own["files"]] == [first.file_id, second.file_id]
    assert own["usage"]["used_files"] == 13
    assert own["next_offset"] is None
    for denied in (others[0].file_id, "../data", "0" * 32, "*"):
        result = json.loads(await tools["delete_file"].ainvoke({"file_id": [first.file_id, denied]}))
        assert not result["ok"]
        assert alice.read(first.file_id) == b"a"
    result = json.loads(await tools["delete_file"].ainvoke({"file_id": [first.file_id, second.file_id, first.file_id]}))
    assert result["data"]["freed_bytes"] == 3
    assert result["data"]["usage"]["used_files"] == 11
    assert all(not alice.can_delete(r.owner_key) for r in alice.list())


@pytest.mark.parametrize(("role", "allowed"), [("admin", True), ("owner", True), ("member", False), (None, False)])
async def test_shared_file_cleanup_uses_requester_role_even_when_bot_is_admin(tmp_path, role, allowed):
    members = [SimpleNamespace(id="bot", role=SimpleNamespace(name="admin"))]
    if role:
        members.append(SimpleNamespace(id="requester", role=SimpleNamespace(name=role)))
    shared = workspace(tmp_path).save(b"shared", "a.txt")
    other = workspace(tmp_path, session_id="other").save(b"foreign", "a.txt")
    private = workspace(tmp_path, user_id="requester", is_private=True).save(b"private", "p.txt")
    tools = toolset(tmp_path, user_id="requester", group_members=members)
    entry, = json.loads(await tools["list_files"].ainvoke({}))["data"]["files"]
    assert entry["mine"] is False
    assert entry["can_delete"] is allowed
    for forbidden in [other.file_id, private.file_id, "../data", "*"]:
        result = json.loads(await tools["delete_file"].ainvoke({"file_id": forbidden}))
        assert not result["ok"]
    assert json.loads(await tools["delete_file"].ainvoke({"file_id": shared.file_id}))["ok"] is allowed
    assert workspace(tmp_path, session_id="other").read(other.file_id) == b"foreign"
    assert workspace(tmp_path, user_id="requester", is_private=True).read(private.file_id) == b"private"


async def test_group_limits_are_live_and_cannot_be_evaded_by_switching_accounts(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import plugin_config
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileTaskError

    monkeypatch.setattr(plugin_config, "agent_workspace_group_mib", 1)
    monkeypatch.setattr(plugin_config, "agent_workspace_total_mib", 2)
    first = workspace(tmp_path)
    second = workspace(tmp_path, user_id="member", bot_id="peer")
    original = first.save(b"0" * 1048576, "binary.bin")
    with pytest.raises(FileTaskError, match="已满"):
        second.save(b"a", "extra.txt")
    monkeypatch.setattr(plugin_config, "agent_workspace_group_mib", 3)
    second.save(b"1" * 1048576, "another.bin")
    with pytest.raises(FileTaskError, match="总空间"):
        workspace(tmp_path, session_id="other").save(b"a", "different.txt")
    assert json.loads(await toolset(tmp_path)["delete_file"].ainvoke({"file_id": original.file_id}))["ok"]
    assert workspace(tmp_path, session_id="other").save(b"a", "different.txt")
    monkeypatch.setattr(plugin_config, "agent_workspace_group_files", 1)
    assert second.list()[0].name == "another.bin"
    assert json.loads(await toolset(tmp_path)["list_files"].ainvoke({}))["data"]["usage"]["remaining_files"] == 0


async def test_group_can_resume_unexpired_legacy_files_with_original_ownership(tmp_path):
    import time
    import hashlib

    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    legacy = hashlib.sha256(json.dumps(["bot", "group", "author", False]).encode()).hexdigest()
    file_id = "a" * 32
    folder = tmp_path / legacy / file_id
    folder.mkdir(parents=True)
    (folder / "data").write_bytes(b"old")
    (folder / "metadata.json").write_text(json.dumps({"file_id": file_id, "name": "v1.txt", "size": 3, "created_at": time.time()}))
    owner = workspace(tmp_path, user_id="author")
    inbox = ChatFileInbox(owner)
    pending = inbox.register(File(id="native", name="original.csv"), message_id="20", index=0, group_id="group")
    descriptor = inbox.directory / (pending.file_id + ".json")
    previous = json.loads(descriptor.read_text(encoding="utf-8"))
    previous.pop("owner_key", None)
    dest = tmp_path / "_incoming" / legacy
    dest.mkdir()
    (dest / descriptor.name).write_text(json.dumps(previous))
    descriptor.unlink()
    editor = toolset(tmp_path, user_id="editor", group_members=[SimpleNamespace(id="author")])
    items = json.loads(await editor["list_files"].ainvoke({}))["data"]["files"]
    assert {r["file_id"] for r in items} == {file_id, pending.file_id}
    assert not any(r["can_delete"] for r in items)
    assert json.loads(await editor["read_file"].ainvoke({"file_id": file_id}))["data"]["text"] == "old"
    assert workspace(tmp_path, user_id="third", bot_id="second").read(file_id) == b"old"
    for handle in (file_id, pending.file_id):
        assert json.loads(await toolset(tmp_path, user_id="author")["delete_file"].ainvoke({"file_id": handle}))["ok"]


def xlsx_bytes(rows):
    book = Workbook()
    assert book.active is not None
    for row in rows:
        book.active.append(row)
    result = io.BytesIO()
    book.save(result)
    book.close()
    return result.getvalue()


async def test_generated_audio_can_recover_from_image_options(tmp_path, monkeypatch):
    import wave

    from nonebot_plugin_alconna import UniMessage

    audio = io.BytesIO()
    with wave.open(audio, "wb") as writer:
        writer.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        writer.writeframes(bytes(1600))
    artifact = workspace(tmp_path).save(audio.getvalue(), "melody.wav")
    sender = toolset(tmp_path, current_message_id="123")["send_file"]
    sent = AsyncMock(return_value=SimpleNamespace(msg_ids=[{"message_id": "456"}]))
    monkeypatch.setattr(UniMessage, "send", sent)
    for extra in ({"text": "这首曲子做好了"}, {"reply_to": "current"}, {"as_image": True}):
        rejected = json.loads(await sender.ainvoke({"file_id": artifact.file_id, **extra}))
        assert rejected["delivery_state"] == "not_attempted"
        assert rejected["retryable"], rejected["reason_code"]
        assert rejected["data"]["file_id"] == artifact.file_id
    sent.assert_not_awaited()
    result = json.loads(await sender.ainvoke({"file_id": artifact.file_id}))
    assert result["reason_code"] == "file_sent"
    sent.assert_awaited_once()


@pytest.mark.parametrize("suffix", ["html", "svg", "py", "js", "css", "yaml", "toml"])
async def test_source_files_are_saved_and_read_without_execution(tmp_path, suffix):
    tools = toolset(tmp_path)
    source = '<script>throw new Error("not executed")</script>'
    created = json.loads(await tools["create_file"].ainvoke({"filename": "sample." + suffix, "content": source}))
    assert created["status"] == "succeeded"
    result = json.loads(await tools["read_file"].ainvoke({"file_id": created["data"]["file_id"], "mode": "source"}))
    assert result["data"]["text"] == source


async def test_image_read_selects_gif_frame_and_preserves_scope(tmp_path):
    import base64

    from PIL import Image

    stream = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(stream, format="GIF", save_all=True, append_images=[Image.new("RGB", (8, 8), "blue")], duration=100, loop=0)
    artifact = workspace(tmp_path).save(stream.getvalue(), "animation.gif")
    result = await toolset(tmp_path)["read_file"].ainvoke({"file_id": artifact.file_id, "mode": "image", "frame": 1})
    assert isinstance(result, list)
    assert json.loads(result[0]["text"])["data"]["frame"] == 1
    image = Image.open(io.BytesIO(base64.b64decode(result[1]["image_url"]["url"].split(",")[1])))
    pixel = image.convert("RGB").getpixel((0, 0))
    assert isinstance(pixel, tuple)
    assert pixel[2] > 240
    denied = json.loads(await toolset(tmp_path, session_id="other")["read_file"].ainvoke({"file_id": artifact.file_id, "mode": "image"}))
    assert denied["status"] == "failed"
    missing = json.loads(await toolset(tmp_path)["read_file"].ainvoke({"file_id": artifact.file_id, "mode": "image", "frame": 3}))
    assert missing["reason_code"] == "invalid_frame"


def test_workspace_isolation_persistence_and_expiry(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import file_workspace as module

    store = workspace(tmp_path)
    file = store.save(b"private", "../../secret.txt")
    assert file.name == "secret.txt"
    assert workspace(tmp_path).read(file.file_id) == b"private"
    assert workspace(tmp_path, user_id="other", bot_id="other").directory == store.directory
    for scope in ({"session_id": "other"}, {"is_private": True}):
        other = workspace(tmp_path, **scope)
        assert other.list() == []
        with pytest.raises(module.FileTaskError, match="不存在"):
            other.read(file.file_id)
    with pytest.raises(module.FileTaskError, match="路径"):
        store.read("../secret.txt")
    monkeypatch.setattr(module.time, "time", lambda: file.created_at + module.FILE_TTL_SECONDS + 10)
    assert store.list() == []
    module.cleanup_workspace(tmp_path)
    assert not (store.directory / file.file_id).exists()


async def test_private_file_cleanup_remains_scoped_to_original_user_and_bot(tmp_path):
    private = toolset(tmp_path, is_private=True)
    item = json.loads(await private["create_file"].ainvoke({"filename": "only.txt", "content": "private"}))["data"]
    for foreign in (toolset(tmp_path, is_private=True, bot_id="another"),
                    toolset(tmp_path, is_private=True, user_id="another"), toolset(tmp_path)):
        assert not json.loads(await foreign["list_files"].ainvoke({}))["data"]["files"]
        assert not json.loads(await foreign["delete_file"].ainvoke({"file_id": item["file_id"]}))["ok"]
    assert json.loads(await private["delete_file"].ainvoke({"file_id": item["file_id"]}))["ok"]


def test_pressure_reclaims_only_the_least_recently_used_artifacts_even_for_uploads(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import plugin_config
    from nonebot_plugin_ai_groupmate.agent import file_workspace as module

    monkeypatch.setattr(plugin_config, "agent_workspace_group_files", 2)
    alice, bob = workspace(tmp_path), workspace(tmp_path, user_id="bob", bot_id="second")
    other = workspace(tmp_path, session_id="other")
    keep = other.save(b"unrelated", "other")
    active = alice.save(b"current", "editing")
    uploaded = bob.save(b"original", "upload", source_key="inbox:123")
    clock = [uploaded.created_at + 3600]
    monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: clock[0]))
    assert bob.read(active.file_id) == b"current"
    clock[0] += 3600
    assert len(alice.list()) == 2
    assert alice.usage()["remaining_files"] == 0
    new = alice.save(b"new", "new")
    assert {item.file_id for item in bob.list()} == {active.file_id, new.file_id}
    assert not bob.find_source("inbox:123")
    assert other.read(keep.file_id) == b"unrelated"


def test_pressure_reserves_whole_export_before_removing_anything(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import file_workspace as module

    store = workspace(tmp_path)
    other = workspace(tmp_path, session_id="other")
    first = other.save(b"aaa", "old")
    local = store.save(b"bbb", "newer")
    monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: local.created_at + 3600))
    monkeypatch.setattr(store, "_limits", lambda: (3, 6, 6))
    with pytest.raises(module.FileTaskError):
        store.save_outputs([("a", b"aaaa"), ("b", b"bbb")])
    assert other.list() == [first]
    assert store.list() == [local]
    original = store._write

    def fail_second(data, name):
        if name == "b":
            raise OSError("write error")
        return original(data, name)

    monkeypatch.setattr(store, "_write", fail_second)
    with pytest.raises(OSError, match="write error"):
        store.save_outputs([("a", b"a"), ("b", b"bb")])
    assert other.list() == [first]
    assert store.list() == [local]
    monkeypatch.setattr(store, "_write", original)
    store.save_outputs([("a", b"a"), ("b", b"bb")])
    assert not other.list()
    assert local in store.list()


def test_global_free_space_excludes_expired_files_before_next_sweep(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import plugin_config
    from nonebot_plugin_ai_groupmate.agent import file_workspace as module

    monkeypatch.setattr(plugin_config, "agent_workspace_total_mib", 1)
    old = workspace(tmp_path).save(b"x" * 1048576, "old.bin")
    another = workspace(tmp_path, session_id="another")
    assert another.usage()["remaining_bytes"] == 0
    monkeypatch.setattr(module.time, "time", lambda: old.created_at + module.FILE_TTL_SECONDS + 10)
    assert another.usage()["remaining_bytes"] == 1048576
    assert another.save(b"x" * 1048576, "new.bin")


def test_workspace_limits_and_cleanup_preserves_unrelated_paths(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import file_workspace as module

    sentinel = tmp_path / "unrelated.txt"
    sentinel.write_text("keep")
    os.utime(sentinel, (0, 0))
    store = workspace(tmp_path, is_private=True)
    monkeypatch.setattr(module, "MAX_SCOPE_FILES", 1)
    store.save(b"data", "first.txt")
    with pytest.raises(module.FileTaskError, match="已满"):
        store.save(b"data", "second.txt")
    with pytest.raises(module.FileTaskError, match="10 MB"):
        store.save(b"x" * (module.MAX_FILE_BYTES + 1), "large.bin")
    module.cleanup_workspace(tmp_path)
    assert sentinel.read_text() == "keep"


@pytest.mark.asyncio
async def test_http_download_pins_ip_and_validates_redirects(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import web_fetch as module

    looked_up = []
    requests = []

    def resolve(host, port, **kwargs):
        looked_up.append(host)
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    def respond(request):
        requests.append(request)
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "https://cdn.example.org/files/table.csv"})
        return httpx.Response(200, content=b"a,b\n1,2", headers={"content-type": "text/csv", "content-disposition": "attachment; filename*=UTF-8''report.csv"})

    original = httpx.AsyncClient
    monkeypatch.setattr(module.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs))
    result = await module.download_public_url("https://example.org/start")
    assert result.name == "report.csv"
    assert result.url == "https://cdn.example.org/files/table.csv"
    assert result.data == b"a,b\n1,2"
    assert looked_up == ["example.org", "cdn.example.org"]
    assert all(request.url.host == "93.184.216.34" for request in requests)
    assert requests[0].headers["host"] == "example.org"
    assert requests[1].extensions["sni_hostname"] == "cdn.example.org"


@pytest.mark.asyncio
@pytest.mark.parametrize("addresses", [["127.0.0.1"], ["::1"], ["169.254.169.254"], ["93.184.216.34", "10.0.0.1"]])
async def test_download_blocks_private_and_mixed_dns(monkeypatch, addresses):
    from nonebot_plugin_ai_groupmate.agent import web_fetch as module

    monkeypatch.setattr(module.socket, "getaddrinfo", lambda *args, **kwargs: [(2, 1, 6, "", (ip, 443)) for ip in addresses])
    with pytest.raises(module.FileTaskError, match="公开网络"):
        await module.download_public_url("https://example.org/file")


@pytest.mark.asyncio
async def test_redirect_cannot_reach_internal_network(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import web_fetch as module

    calls = []

    def resolve(host, port, **kwargs):
        return [(2, 1, 6, "", ("127.0.0.1" if host == "internal.example" else "93.184.216.34", port))]

    def respond(request):
        calls.append(request)
        return httpx.Response(302, headers={"location": "http://internal.example/secret"})

    original = httpx.AsyncClient
    monkeypatch.setattr(module.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs))
    with pytest.raises(module.FileTaskError, match="公开网络"):
        await module.download_public_url("https://example.org/file")
    assert len(calls) == 1


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://user:pass@example.org", "https://example.org:9000", "https://example.org/\nsecret"])
def test_invalid_download_urls(url):
    from nonebot_plugin_ai_groupmate.agent.web_fetch import public_url
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileTaskError

    with pytest.raises(FileTaskError):
        public_url(url)


@pytest.mark.asyncio
async def test_chunked_body_limit_without_content_length(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import web_fetch as module

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"a" * 100
            yield b"b" * 100

    original = httpx.AsyncClient
    monkeypatch.setattr(module, "MAX_FILE_BYTES", 150)
    monkeypatch.setattr(module.socket, "getaddrinfo", lambda *args, **kwargs: [(2, 1, 6, "", ("93.184.216.34", 443))])
    monkeypatch.setattr(module.httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Body())), **kwargs))
    with pytest.raises(module.FileTaskError, match="10 MB"):
        await module.download_public_url("https://example.org/file")


def test_html_extraction_keeps_tables_links_and_drops_scripts():
    from nonebot_plugin_ai_groupmate.agent.file_content import extract_html

    title, text, links = extract_html(b'<title>Prices</title><script>steal()</script><table><tr><th>A</th><th>B</th></tr><tr><td>2</td><td>3</td></tr></table><a href="../data.xlsx">Download</a>', "https://example.org/news/page")
    assert title == "Prices"
    assert "steal" not in text
    assert "A | B" in text
    assert "2 | 3" in text
    assert links == [{"text": "Download", "url": "https://example.org/data.xlsx"}]


@pytest.mark.asyncio
async def test_long_documents_are_contiguously_readable(tmp_path):
    tools = toolset(tmp_path)
    original = '甲\n乙"' * 1600
    file = json.loads(await tools["create_file"].ainvoke({"filename": "long.txt", "content": original}))["data"]
    pieces, offset = [], 0
    while offset is not None:
        raw = await tools["read_file"].ainvoke({"file_id": file["file_id"], "offset": offset})
        assert len(raw) < 6000
        result = json.loads(raw)["data"]
        pieces.append(result["text"])
        assert result["safety_notice"]
        offset = result["next_offset"]
    assert "".join(pieces) == original
    assert json.loads(await toolset(tmp_path)["list_files"].ainvoke({}))["data"]["files"][0]["file_id"] == file["file_id"]


def test_docx_and_text_pdf_extraction():
    from docx import Document
    from pypdf import PdfWriter
    from pypdf.generic import NameObject, DictionaryObject, DecodedStreamObject

    from nonebot_plugin_ai_groupmate.agent.file_content import extract_document

    document = Document()
    document.add_paragraph("Report")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Total"
    table.cell(0, 1).text = "42"
    output = io.BytesIO()
    document.save(output)
    assert "Total | 42" in extract_document(output.getvalue(), "report.docx")[0]

    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 100 Td (Total 42) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = io.BytesIO()
    writer.write(output)
    assert "Total 42" in extract_document(output.getvalue(), "report.pdf")[0]


def test_office_expansion_limit(monkeypatch):
    from nonebot_plugin_ai_groupmate.agent import file_content as module

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("large.xml", "a" * 1000)
    monkeypatch.setattr(module, "MAX_UNPACKED_BYTES", 100)
    with pytest.raises(module.FileTaskError, match="解压"):
        module.validate_office_zip(output.getvalue())


@pytest.mark.asyncio
async def test_table_summary_checks_all_rows_and_refuses_formulas(tmp_path):
    tools = toolset(tmp_path)
    store = workspace(tmp_path)
    original = store.save(xlsx_bytes([["类别", "金额"], ["A", 0.1], ["B", -3], ["A", 0.2]]), "data.xlsx")
    result = json.loads(await tools["summarize_table"].ainvoke({"file_id": original.file_id, "group_by": ["类别"], "value_columns": ["金额"]}))
    assert result["status"] == "succeeded"
    assert result["data"]["preview"] == [["A", 0.3], ["B", -3.0]]
    assert result["data"]["input_rows"] == 3
    generated = load_workbook(io.BytesIO(store.read(result["data"]["file_id"])), data_only=False)
    assert generated.active is not None
    assert generated.active["B3"].value == -3
    generated.close()
    invalid = store.save(xlsx_bytes([["类别", "金额"], ["A", "=1+2"]]), "formula.xlsx")
    failure = json.loads(await tools["summarize_table"].ainvoke({"file_id": invalid.file_id, "group_by": ["类别"], "value_columns": ["金额"]}))
    assert failure["reason_code"] == "non_numeric_cell"


@pytest.mark.asyncio
async def test_creation_never_executes_spreadsheet_formulas(tmp_path):
    tools = toolset(tmp_path)
    data = json.loads(await tools["create_file"].ainvoke({"filename": "report.xlsx", "content": json.dumps([["value"], ['=WEBSERVICE("https://example.org")']])}))["data"]
    book = load_workbook(io.BytesIO(workspace(tmp_path).read(data["file_id"])))
    assert book.active is not None
    assert book.active["A2"].data_type == "s"
    book.close()


@pytest.mark.asyncio
async def test_send_unknown_delivery_is_not_retried(tmp_path, monkeypatch):
    from nonebot_plugin_alconna import UniMessage

    tools = toolset(tmp_path)
    created = json.loads(await tools["create_file"].ainvoke({"filename": "result.txt", "content": "result"}))["data"]
    sender = AsyncMock(side_effect=RuntimeError("adapter unavailable"))
    monkeypatch.setattr(UniMessage, "send", sender)
    result = json.loads(await tools["send_file"].ainvoke({"file_id": created["file_id"]}))
    assert result["status"] == "failed"
    assert result["delivery_state"] == "unknown"
    second = json.loads(await tools["send_file"].ainvoke({"file_id": created["file_id"]}))
    assert second["reason_code"] == "duplicate_file"
    assert sender.await_count == 1


@pytest.mark.asyncio
async def test_expired_request_cannot_download_or_send(tmp_path, monkeypatch):
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate.agent import file_tools

    download = AsyncMock()
    sender = AsyncMock()
    monkeypatch.setattr(file_tools, "download_public_url", download)
    monkeypatch.setattr(UniMessage, "send", sender)
    tools = toolset(tmp_path, request_id="expired-request")
    for name, args in [("fetch_url", {"url": "https://example.org"}), ("send_file", {"file_id": "0" * 32})]:
        result = json.loads(await tools[name].ainvoke(args))
        assert result["reason_code"] == "request_expired"
    download.assert_not_called()
    sender.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("private", [True, False])
async def test_file_tools_are_wired_into_group_and_private_agents(tmp_path, monkeypatch, enabled, private):
    from nonebot_plugin_uninfo.model import Role, User, Member

    from nonebot_plugin_ai_groupmate import agent

    captured = {}
    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(agent.plugin_config, "agent_file_tools_enabled", enabled)
    for name in ("get_user_relation_context", "get_group_context", "get_recent_relations_context"):
        monkeypatch.setattr(agent, name, AsyncMock(return_value=""))
    monkeypatch.setattr(agent, "build_registered_agent_extensions", AsyncMock(return_value=([], [], [])))
    monkeypatch.setattr(agent, "get_chat_model", lambda: object())

    def build(model, tools, system_prompt, **kwargs):
        captured.update(base={item.name for item in kwargs["base_tools"]}, by_skill=kwargs["tools_by_skill"])
        return object()

    monkeypatch.setattr(agent, "build_chat_graph", build)
    members = [Member(User("file-user"), roles=[Role("ADMIN", 2, "admin")])]
    await agent.create_chat_graph(SimpleNamespace(commit=AsyncMock()), "file-integration-group", None, "file-user", "User",
                                  history=[], is_private=private, group_members=members if not private else None)
    assert "fetch_url" not in captured["base"]
    assert ("send_file" in captured["base"]) is enabled
    assert ("file_tools" in captured["by_skill"]) is enabled
    if enabled:
        tools = {item.name: item for item in captured["by_skill"]["file_tools"]}
        assert "fetch_url" in tools
        other = workspace(tmp_path / "agent_files", session_id="file-integration-group", user_id="other")
        item = other.save(b"data", "shared.txt")
        result = json.loads(await tools["delete_file"].ainvoke({"file_id": item.file_id}))
        assert result["ok"] is not private


@pytest.mark.asyncio
async def test_full_agent_fetch_download_summarize_and_send(tmp_path, monkeypatch):
    """Exercise real graph + HTTP + file parsers, stubbing only transport/model/channel."""
    from nonebot_plugin_alconna import UniMessage
    from langchain_core.messages import AIMessage, ToolMessage, HumanMessage

    from nonebot_plugin_ai_groupmate.agent import web_fetch
    from nonebot_plugin_ai_groupmate.agent.graph import build_chat_graph
    from nonebot_plugin_ai_groupmate.agent.file_tools import FILE_TOOLS_PROMPT
    from nonebot_plugin_ai_groupmate.agent.common_tools import finish
    from nonebot_plugin_ai_groupmate.agent.custom_tools import AgentSkill, AgentToolContext, create_agent_skill_loader_tool

    spreadsheet = xlsx_bytes([["Category", "Amount"], ["A", 10], ["B", 5], ["A", 20]])

    def respond(request):
        if request.url.path == "/page":
            return httpx.Response(200, headers={"content-type": "text/html"}, content=b'<h1>Data</h1><a href="/data.xlsx">Excel</a>')
        assert request.url.path == "/data.xlsx"
        return httpx.Response(200, content=spreadsheet, headers={"content-type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"})

    original = httpx.AsyncClient
    monkeypatch.setattr(web_fetch.socket, "getaddrinfo", lambda *args, **kwargs: [(2, 1, 6, "", ("93.184.216.34", 443))])
    monkeypatch.setattr(web_fetch.httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(respond), **kwargs))
    sent = []

    async def send(message, **kwargs):
        sent.append((message, kwargs))
        return SimpleNamespace(msg_ids=[{"message_id": "42"}])

    monkeypatch.setattr(UniMessage, "send", send)

    class Model:
        def __init__(self):
            self.step = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, **kwargs):
            results = [json.loads(message.content) for message in messages if isinstance(message, ToolMessage) and isinstance(message.content, str) and message.content]
            if results:
                assert results[-1]["status"] == "succeeded"
            if self.step == 0:
                name, args = "load_agent_skill", {"skill_name": "file_tools"}
            elif self.step == 1:
                name, args = "fetch_url", {"url": "https://example.org/page"}
            elif self.step == 2:
                name, args = "fetch_url", {"url": results[-1]["data"]["links"][0]["url"], "read_preview": False}
            elif self.step == 3:
                self.input_id = results[-1]["data"]["file_id"]
                name, args = "read_file", {"file_id": self.input_id}
            elif self.step == 4:
                assert results[-1]["data"]["columns"] == ["Category", "Amount"]
                name, args = "summarize_table", {"file_id": self.input_id, "group_by": ["Category"], "value_columns": ["Amount"]}
            elif self.step == 5:
                self.output_id = results[-1]["data"]["file_id"]
                name, args = "read_file", {"file_id": self.output_id}
            elif self.step == 6:
                assert "A,30" in results[-1]["data"]["text"]
                name, args = "send_file", {"file_id": self.output_id}
            else:
                name, args = "finish", {}
            self.step += 1
            return AIMessage(content="", tool_calls=[{"id": f"call-{self.step}", "name": name, "args": args}])

    model = Model()
    from nonebot_plugin_alconna import Target

    ctx = AgentToolContext(db_session=None, session_id="group", request_id=None, user_id="user", user_name="User",
                           interface=None, send_target=Target("group"), is_private=False)
    loader = create_agent_skill_loader_tool([AgentSkill("file_tools", "处理网页与文件", FILE_TOOLS_PROMPT)], ctx)
    assert loader is not None
    file_tools = list(toolset(tmp_path).values())
    send_file = next(item for item in file_tools if item.name == "send_file")
    deferred = [item for item in file_tools if item.name != "send_file"]
    tools = [*file_tools, loader, finish]
    assert "download_file" not in {tool.name for tool in tools}
    graph = build_chat_graph(model, tools, "Read the web page, download Excel, summarize and deliver.",
                             base_tools=[loader, send_file, finish], tools_by_skill={"file_tools": deferred})
    result = await graph.ainvoke({"messages": [HumanMessage(content="Summarize the Excel on this web page and send me the file.")], "session_id": "group", "request_id": None})
    # Successful terminal file delivery ends the run without a separate finish call.
    assert result["reply_count"] == 1
    assert model.step == 7
    assert len(sent) == 1
    assert sent[0][1]["fallback"] is False
    assert sent[0][1]["target"].id == "group"
    segment = sent[0][0][0]
    book = load_workbook(io.BytesIO(segment.path.read_bytes()))
    assert book.active is not None
    assert list(book.active.values) == [("Category", "Amount_sum"), ("A", 30), ("B", 5)]
    book.close()


@pytest.mark.asyncio
async def test_connected_group_bots_can_deliver_existing_files_without_crossing_groups(tmp_path, monkeypatch):
    import nonebot

    from nonebot_plugin_ai_groupmate.agent import file_workspace as module

    monkeypatch.setattr(nonebot, "get_bots", lambda: {"bot": object(), "peer": object()})
    old = workspace(tmp_path).save(b"picture", "desert_boss.png")
    peer = workspace(tmp_path, bot_id="peer", user_id="other")
    assert peer.read(old.file_id) == b"picture"
    assert old.file_id in [item.file_id for item in peer.list()]
    for scope in ({"session_id": "other"}, {"is_private": True}):
        with pytest.raises(module.FileTaskError):
            workspace(tmp_path, **{"bot_id": "peer", **scope}).read(old.file_id)
    tools = toolset(tmp_path, bot_id="peer", user_id="other")
    from nonebot_plugin_alconna import UniMessage

    sender = AsyncMock(return_value=SimpleNamespace(msg_ids=[{"message_id": "42"}]))
    monkeypatch.setattr(UniMessage, "send", sender)
    result = json.loads(await tools["send_file"].ainvoke({"file_id": old.file_id}))
    assert result["status"] == "succeeded"
    sender.assert_awaited_once()
