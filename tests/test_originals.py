import json
from uuid import uuid4
from types import SimpleNamespace

import pytest
from test_rounds import play as play, flash_judge as flash_judge
from test_discovery import explorer as explorer
from test_chat_files import incoming as incoming
from test_file_tools import workspace
from test_animation_edits import animation
from test_inbound_conversation import deliver_message as deliver_message
from nonebot.adapters.onebot.v11 import Message, MessageSegment


def tools(db, root, group, **kwargs):
    from nonebot_plugin_ai_groupmate.agent.file_tools import create_file_tools

    return {t.name: t for t in create_file_tools(db, group, None, root=root, user_id="alice", bot_id="bot", platform="qq",
                                                 is_private=False, bot_name="bot", send_target=None, **kwargs)}


def record(group, mid, parts, *, user="alice", scope="group"):
    from nonebot_plugin_ai_groupmate.model import StructuredMessage
    return StructuredMessage(platform="qq", scope=scope, session_id=group, platform_id=mid, sender_id=user, sender_name=user,
                             sender_kind="user", bot_id="bot", parts=parts)


async def test_recent_and_explicit_originals_preserve_bytes_and_scope(tmp_path):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import MediaStorage

    group = uuid4().hex
    data = animation()
    (tmp_path / "original.jpg").write_bytes(data)
    async with get_session() as db:
        media = MediaStorage(file_hash=uuid4().hex, file_path="original.jpg", description="")
        db.add(media)
        await db.flush()
        part = {"type": "image", "media_id": str(media.media_id)}
        db.add_all([record(group, "440", [part, part]), record(group, "441", [part], scope="private"),
                    record(group + "-other", "442", [part]), record(group, "443", [part], user="bob")])
        await db.commit()
        get = tools(db, tmp_path / "files", group, replied_message_id="440", pic_dir=tmp_path)["get_original"]
        recent = json.loads(await get.ainvoke({"message_id": "recent"}))
        assert [row["message_id"] for row in recent["data"]["candidates"]] == ["440"]
        assert json.loads(await get.ainvoke({}))["reason_code"] == "ambiguous_original"
        for target in ("441", "442"):
            assert not json.loads(await get.ainvoke({"message_id": target}))["ok"]
        result = json.loads(await get.ainvoke({"index": 2}))
        assert result["ok"], result
        assert result["data"]["frame_count"] == 12
        assert result["data"]["name"].endswith(".gif")
        saved = result["data"]["file_id"]
        assert workspace(tmp_path / "files", session_id=group, user_id="alice").read(saved) == data
        assert json.loads(await get.ainvoke({"index": 2}))["data"]["file_id"] == saved


async def test_restricted_continuation_can_only_process_bound_files(tmp_path, incoming):
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.originals import AttachmentTask
    from nonebot_plugin_ai_groupmate.agent.chat_file_inbox import ChatFileInbox

    group = uuid4().hex
    _, bot, event, download = incoming
    files = workspace(tmp_path, session_id=group, user_id="alice")
    raw = animation()
    download.return_value.data = raw
    own = ChatFileInbox(files).register(File(id="file-on-qq", name="upload.gif"), message_id="notice", index=0, group_id=group, metadata={"busid": 9})
    unrelated = files.save(raw, "another.gif")
    task = AttachmentTask("304", "镜像翻转", "305")
    async with get_session() as db:
        db.add(record(group, "305", [{"type": "file", "file_id": own.file_id, "name": own.name}]))
        await db.commit()
        t = tools(db, tmp_path, group, continuation=task, bot=bot, event=event, replied_message_id="305")
        assert not {"delete_file", "list_files", "fetch_url"}.intersection(t)
        for name, args in (("get_original", {"file_id": unrelated.file_id}), ("read_file", {"file_id": unrelated.file_id}),
                           ("transform_gif", {"file_id": unrelated.file_id, "mirror": True}), ("send_file", {"file_id": unrelated.file_id})):
            assert json.loads(await t[name].ainvoke(args))["reason_code"] == "outside_task"
        download.assert_not_awaited()
        result = json.loads(await t["get_original"].ainvoke({}))
        assert result["ok"], result
        fid = result["data"]["file_id"]
        assert files.read(fid) == raw
        assert json.loads(await t["send_file"].ainvoke({"file_id": fid}))["reason_code"] == "outside_task"
        modified = json.loads(await t["transform_gif"].ainvoke({"file_id": fid, "mirror": True}))
        assert modified["data"]["file_id"] in task.outputs
        bot.call_api.assert_awaited_once_with("get_group_file_url", file_id="file-on-qq", group_id=group, busid=9)
        download.assert_awaited_once()


@pytest.mark.parametrize(("sender", "action", "anchor", "expected"), [
    ("member-1", "resume", "321", True), ("member-1", "resume", "320", False),
    ("member-2", "resume", "321", False), ("member-1", "reply", "321", False),
])
async def test_empty_quote_resumes_only_authenticated_exchange(play, flash_judge, monkeypatch, tmp_path, incoming, sender, action, anchor, expected):
    from nonebot_plugin_alconna import File, UniMessage

    from nonebot_plugin_ai_groupmate import agent

    group = play.group
    _, bot, _, download = incoming
    monkeypatch.setattr(play.plugin.plugin_config, "message_refactor_pilot_groups", [group])
    monkeypatch.setattr(play.plugin.plugin_config, "agent_file_tools_enabled", True)
    monkeypatch.setattr(play.plugin.plugin_config, "agent_execution_backend", "local")
    monkeypatch.setattr(play.plugin, "plugin_data_dir", tmp_path)
    monkeypatch.setattr(agent, "plugin_data_dir", tmp_path)
    await play.deliver(group, "321", "把销量按地区汇总", addressed=True)
    play.model.decisions.append(("reply_user", {"content": "需要那张表格。", "next_step": "end"}))
    await play.run()
    await play.deliver(group, "322", "", message=UniMessage(File(id="my-table", name="data.csv")), user_id=sender)
    judge = flash_judge(action, anchor=anchor)
    await play.deliver(group, "323", "", original_message=Message([MessageSegment.reply(322), MessageSegment.at("bot-1")]),
                       reply=SimpleNamespace(sender=SimpleNamespace(user_id=sender), message_id="322"))
    play.queued.await_args.args[1].bot.call_api = bot.call_api
    play.model.decisions.append(("finish", {}))
    await play.run()
    if expected:
        assert "attachment_candidate" in str(judge.await_args), str(judge.await_args)[-1800:]
        assert "original_ready" in play.model.inputs[-1], play.model.inputs[-1][-1600:]
        assert {"get_original", "read_file", "summarize_table", "transform_gif", "send_file"} <= play.model.tools[-1]
        assert not {"run_code", "fetch_url", "delete_file", "load_agent_skill"} & play.model.tools[-1]
        await play.deliver(group, "324", "", original_message=Message([MessageSegment.reply(322), MessageSegment.at("bot-1")]),
                           reply=SimpleNamespace(sender=SimpleNamespace(user_id=sender), message_id="322"))
        await play.run()
        assert len(play.model.inputs) == 2
        download.assert_awaited_once()
    else:
        download.assert_not_awaited()
        if action == "reply":
            assert play.model.tools[-1] == {"reply_user", "finish"}
        else:
            assert len(play.model.inputs) == 1


async def test_remote_directory_is_scoped_lazy_and_preserves_uploader(tmp_path, monkeypatch, incoming):
    from nonebot_plugin_ai_groupmate.agent import file_tools
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileTaskError

    _, bot, event, download = incoming
    monkeypatch.setattr(file_tools, "is_onebot_context", lambda *_: True)
    group = "987"
    bot.call_api.side_effect = [
        {"folders": [{"group_id": 987, "folder_id": "folder-id", "folder_name": "works"}]},
        {"files": [
            {"group_id": 988, "file_id": "other", "file_name": "anim.gif", "uploader": 13, "file_size": 5},
            {"group_id": 987, "file_id": "real", "file_name": "Anim.GIF", "uploader": 12, "file_size": 5, "busid": 8},
        ]},
        {"url": "https://cdn.example.org/real"},
    ]
    t = tools(None, tmp_path, group, bot=bot, event=event)
    assert "list_group_files" in t
    folders = json.loads(await t["list_group_files"].ainvoke({}))["data"]["items"]
    assert "folder-id" not in str(folders)
    assert not json.loads(await t["list_group_files"].ainvoke({"folder": "folder-id"}))["ok"]
    selected = json.loads(await t["list_group_files"].ainvoke({"folder": folders[0]["folder"], "query": ".gif"}))["data"]["items"]
    assert len(selected) == 1
    assert "real" not in str(selected)
    assert bot.call_api.await_count == 2
    download.assert_not_awaited()
    assert not json.loads(await t["get_original"].ainvoke({"file_id": "qq_unknown"}))["ok"]
    assert "list_group_files" not in tools(None, tmp_path, group, bot=bot, event=event, continuation=SimpleNamespace())
    result = json.loads(await t["get_original"].ainvoke({"file_id": selected[0]["file_id"]}))
    assert result["ok"], result
    bot.call_api.assert_awaited_with("get_group_file_url", group_id=group, file_id="real", busid=8)
    assert bot.call_api.await_args_list[1].kwargs["folder_id"] == "folder-id"
    fid = result["data"]["file_id"]
    with pytest.raises(FileTaskError, match="账户|权限|自己|管理|删除"):
        workspace(tmp_path, session_id=group, user_id="alice").delete(fid)
    workspace(tmp_path, session_id=group, user_id="12").delete(fid)


async def test_stale_direct_url_refreshes_through_same_group(tmp_path, incoming):
    from nonebot_plugin_alconna import File

    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileTaskError

    module, bot, event, download = incoming
    download.side_effect = [FileTaskError("http_error", "expired"), download.return_value]
    uploaded = File(id="expired", name="report.csv", url="https://cdn.example.org/stale")
    received = await module.import_chat_file(uploaded, workspace(tmp_path), bot=bot, event=event, message_id="555", group_id="group")
    assert received.name == "report.csv"
    assert download.await_count == 2
    bot.call_api.assert_awaited_once_with("get_group_file_url", file_id="expired", group_id="group")


async def test_missing_upload_checks_the_precise_original_and_keeps_multiframe_evidence(tmp_path):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.model import MediaStorage
    from nonebot_plugin_ai_groupmate.agent.originals import AttachmentTask, open_attachment
    from nonebot_plugin_ai_groupmate.agent.history_image_tools import create_history_image_tool

    group = uuid4().hex
    raw = animation()
    (tmp_path / "art.gif").write_bytes(raw)
    files = workspace(tmp_path / "files", session_id=group, user_id="alice")
    async with get_session() as db:
        media = MediaStorage(file_hash=uuid4().hex, file_path="art.gif", description="")
        db.add(media)
        await db.flush()
        db.add_all([record(group, "431", [{"type": "image", "media_id": str(media.media_id)}]),
                    record(group, "434", [{"type": "file", "file_id": uuid4().hex, "name": "expired.gif"}])])
        await db.commit()
        cfg = SimpleNamespace(message_refactor_pilot_groups=["*"], agent_file_tools_enabled=True)
        view = create_history_image_tool(db, group, None, pic_dir=tmp_path, workspace=files, config=cfg, platform="qq", is_private=False)
        result = await view.ainvoke({"message_id": "431"})
        stats = json.loads(result[0]["text"])["data"]["images"][0]
        assert stats["source_frames"] == 12
        assert stats["preview_frames"] < 12
        assert not files.list()
        task = AttachmentTask("432", "调亮动图", "434", "431")
        t = tools(db, tmp_path / "files", group, continuation=task, pic_dir=tmp_path)
        evidence = await open_attachment(task, t["get_original"])
        assert "file_not_found" in evidence
        assert "original_ready" in evidence
        assert len(task.inputs) == 1
        assert files.read(next(iter(task.inputs))) == raw
