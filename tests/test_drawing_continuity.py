"""Multi-turn image editing using the real delivery receipts and scoped image tools."""

import json
from uuid import uuid4
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from test_drawing_jobs import request
from test_image_generation import png, image_config


@pytest.fixture
async def studio(monkeypatch, tmp_path, benign_drawing_reviewer):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate.agent import image_generation_tools as drawing
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileWorkspace
    from nonebot_plugin_ai_groupmate.agent.image_generation import GeneratedImage

    provider = AsyncMock(return_value=GeneratedImage(png("green"), {}))
    monkeypatch.setattr(drawing, "request_image", provider)
    workspace = FileWorkspace(tmp_path / "agent_files", session_id=uuid4().hex, user_id="alice",
                              bot_id="bot", is_private=False, peer_bot_ids=())
    async with get_session() as db:
        yield db, workspace, provider


async def delivered(db, workspace, message_id="-123456", color="red", **changes):
    from nonebot_plugin_ai_groupmate import drawing_jobs as jobs

    spec = replace(request(), session_id=workspace.session_id, prompt="夜市的蓝色小车", reference_file_ids=())
    job = await jobs.enqueue_drawing(db, replace(spec, fingerprint=uuid4().hex * 2, **changes))
    assert await jobs.claim_generation(db, job.job_id, "worker")
    artifact = workspace.save(png(color), "gpt-image.png", content_type="image/png", source_key=f"drawing-job:{job.job_id}")
    assert await jobs.complete_generation(db, job.job_id, "worker", artifact.file_id)
    assert await jobs.claim_delivery(db, job.job_id, "worker")
    workspace.publish_image(artifact.file_id, message_id)
    assert await jobs.finish_delivery(db, job.job_id, "worker", message_id=message_id)
    await db.commit()
    return artifact.file_id


def edit_tool(db, workspace, **kwargs):
    from nonebot_plugin_ai_groupmate.agent.image_generation_tools import create_image_generation_tool

    return create_image_generation_tool(
        db, workspace.session_id, None, config=image_config(), workspace=workspace,
        pic_dir=workspace.root.parent, current_message_id="command", replied_message_id="sample",
        current_user_id=workspace.user_id, bot_id=workspace.bot_id, is_private=workspace.is_private,
        platform="qq", **kwargs,
    )


async def add_sample(db, workspace):
    from nonebot_plugin_ai_groupmate.model import MediaStorage
    from nonebot_plugin_ai_groupmate.structured_message import record_inbound

    (workspace.root.parent / "fabric.png").write_bytes(png("blue"))
    sample = MediaStorage(file_hash=uuid4().hex, file_path="fabric.png", description="")
    db.add(sample)
    await db.flush()
    for ident, parts in (("sample", [{"type": "image", "media_id": str(sample.media_id)}]),
                         ("command", [{"type": "text", "text": "把车篷改成这种布料"}])):
        await record_inbound(db, platform="qq", scope="group", session_id=workspace.session_id, platform_id=ident,
                             sender_id="alice", sender_name="Alice", reply_to_id="sample" if ident == "command" else None,
                             parts=parts)
    await db.commit()


async def test_previous_artwork_before_quoted_material_even_if_other_members_drew_more_recently(studio):
    db, workspace, provider = studio
    await delivered(db, workspace, bot_id="peer")
    await delivered(db, workspace, "432", "yellow", user_id="bob")
    await add_sample(db, workspace)
    tool = edit_tool(db, workspace)
    result = json.loads(await tool.ainvoke({
        "prompt": "车篷换这种布料", "purpose": "local_edit",
        "base_image": "previous", "reference_message_ids": ["replied"],
    }))
    assert result["status"] == "succeeded", result
    assert [ref[0] for ref in provider.await_args.args[2]] == [png("red"), png("blue")]


async def test_agent_can_inspect_and_select_an_older_version_outside_the_chat_window(studio, monkeypatch):
    import re

    from nonebot_plugin_ai_groupmate import agent

    db, workspace, provider = studio
    first = await delivered(db, workspace)
    await delivered(db, workspace, "more", "yellow", request_id="revision", prompt="夜市的红色遮阳篷")
    await delivered(db, workspace, "stranger", "purple", user_id="bob", prompt="另一位群友的作品")
    monkeypatch.setattr(agent, "plugin_data_dir", workspace.root.parent)
    monkeypatch.setattr(agent.plugin_config, "image_generation_enabled", True)
    monkeypatch.setattr(agent.plugin_config, "image_generation_api_key", "offline")
    monkeypatch.setattr(agent.plugin_config, "image_generation_background_groups", [])
    monkeypatch.setattr(agent.plugin_config, "initiative_enabled", False)
    _, tools, context = await agent.create_chat_graph(
        db, workspace.session_id, None, "alice", "Alice", history=[], group_members=[], platform_override="qq",
    )
    assert "另一位群友的作品" not in context
    assert "夜市的蓝色小车" in context
    assert "夜市的红色遮阳篷" in context
    assert first not in context
    newest, earlier = re.findall(r"art_[0-9a-f]+", context)
    assert newest != earlier
    bound = {tool.name: tool for tool in tools}
    jobs = json.loads(await bound["get_drawing_jobs"].ainvoke({}))["data"]["jobs"]
    assert [job["artwork"] for job in jobs] == [newest, earlier]
    preview = await bound["view_history_image"].ainvoke({"message_id": earlier})
    assert preview[1]["type"] == "image_url"
    result = await bound["generate_image"].ainvoke({"base_image": earlier, "prompt": "改成清晨", "purpose": "local_edit"})
    assert json.loads(result)["ok"], result
    assert provider.await_args.args[2][0][0] == png("red")


async def test_quoted_base_can_use_a_workspace_file_and_an_earlier_work_as_material(studio):
    db, workspace, provider = studio
    await delivered(db, workspace)
    await add_sample(db, workspace)
    texture = workspace.save(png("orange"), "paper.png")
    result = json.loads(await edit_tool(db, workspace).ainvoke({
        "base_image": "replied", "reference_file_ids": [texture.file_id],
        "reference_message_ids": ["previous"], "purpose": "style_transfer", "prompt": "保留第一张构图",
    }))
    assert result["ok"], result
    assert [x[0] for x in provider.await_args.args[2]] == [png("blue"), png("orange"), png("red")]
    assert "第1张" in provider.await_args.args[1]
    assert "底图" in provider.await_args.args[1]


@pytest.mark.parametrize("target", ["-123456", "123456"])
async def test_missing_history_can_recover_the_specific_delivered_artifact_once(studio, target):
    db, workspace, provider = studio
    await delivered(db, workspace)
    await delivered(db, workspace, "second", "purple", request_id="turn-2")
    await add_sample(db, workspace)
    tool = edit_tool(db, workspace)
    args = {"prompt": "保留招牌只改面料", "reference_message_ids": [target, "replied"]}
    result = json.loads(await tool.ainvoke(args))
    assert result["ok"], result
    assert [x[0] for x in provider.await_args.args[2]] == [png("red"), png("blue")]
    repeat = await tool.ainvoke({**args, "reference_message_ids": ["-123456", "replied"]})
    assert json.loads(repeat) == result
    assert provider.await_count == 1


async def test_missing_input_gives_the_agent_a_verified_repair_and_content_free_trace(studio):
    from nonebot.log import logger

    db, workspace, provider = studio
    previous = await delivered(db, workspace)
    await add_sample(db, workspace)
    tool = edit_tool(db, workspace)
    logs = []
    sink = logger.add(logs.append, format="{message}", filter=lambda log: "[DrawingReference]" in log["message"])
    try:
        args = {"prompt": "private-prompt", "reference_message_ids": ["current", "replied"]}
        error = json.loads(await tool.ainvoke(args))
        assert error["reason_code"] == "reference_not_found"
        assert error["delivery_state"] == "not_attempted"
        assert error["retryable"]
        assert error["data"]["failed_source"] == "current"
        candidate, = error["data"]["available_artworks"]
        assert candidate.startswith("art_")
        provider.assert_not_awaited()
        fixed = json.loads(await tool.ainvoke({
            "prompt": "private-prompt", "base_image": candidate, "reference_message_ids": ["replied"],
        }))
        assert fixed["ok"]
        assert provider.await_count == 1
    finally:
        logger.remove(sink)
    trace = "".join(logs)
    assert "reason=reference_not_found" in trace
    assert "source=current" in trace
    assert "count=2" in trace
    assert all(secret not in trace for secret in (workspace.session_id, previous, "alice", "private-prompt",
                                                  "夜市的蓝色小车", "-123456", "sample", "command"))


async def test_only_published_foreground_drawings_become_candidates_after_restart(studio):
    db, workspace, provider = studio
    prompt = {"base_image": "previous", "prompt": "放大左上角"}
    original = json.loads(await edit_tool(db, workspace).ainvoke({"prompt": "小型盆景"}))
    assert original["ok"]
    assert not json.loads(await edit_tool(db, workspace).ainvoke(prompt))["ok"]
    workspace.publish_image(original["data"]["file_id"], "sent-art")
    unrelated = workspace.save(png("yellow"), "gpt-image.png", content_type="image/png")
    workspace.publish_image(unrelated.file_id, "other-document")
    result = json.loads(await edit_tool(db, workspace).ainvoke(prompt))
    assert result["ok"], result
    assert [ref[0] for ref in provider.await_args.args[2]] == [png("green")]


async def test_same_turn_outputs_require_a_choice_and_do_not_fall_back_after_deletion(studio):
    db, workspace, provider = studio
    first = await delivered(db, workspace)
    latest = await delivered(db, workspace, "another", "purple")
    tool = edit_tool(db, workspace)
    args = {"base_image": "previous", "purpose": "local_edit", "prompt": "改个颜色"}
    choice = json.loads(await tool.ainvoke(args))
    assert choice["reason_code"] == "ambiguous_reference"
    handles = choice["data"]["available_artworks"]
    assert len(handles) == 2
    workspace.delete(latest)
    missing = json.loads(await tool.ainvoke({**args, "base_image": handles[0]}))
    assert not missing["ok"]
    assert missing["data"]["available_artworks"] == [handles[1]]
    assert first not in str(missing)
    provider.assert_not_awaited()


async def test_queued_edit_delivers_the_right_images_even_if_newer_art_arrives(studio, monkeypatch):
    from nonebot_plugin_ai_groupmate import drawing_service
    from nonebot_plugin_ai_groupmate.agent import image_generation_tools
    from nonebot_plugin_ai_groupmate.drawing_runner import run_generation

    db, workspace, provider = studio
    await delivered(db, workspace)
    await add_sample(db, workspace)
    monkeypatch.setattr(drawing_service, "request_image", provider)
    monkeypatch.setattr(image_generation_tools, "is_request_active", AsyncMock(return_value=True))
    config = image_config()
    tool = image_generation_tools.create_image_generation_tool(
        db, workspace.session_id, "drawing-edit", config=config, workspace=workspace, pic_dir=workspace.root.parent,
        current_message_id="command", replied_message_id="sample", current_user_id="alice", background=True,
        bot_id="bot", platform="qq",
    )
    args = {"base_image": "previous", "reference_message_ids": ["replied"],
            "purpose": "local_edit", "prompt": "把第一张里的桌面换成第二张的材质"}
    result = json.loads(await tool.ainvoke(args))
    assert result["reason_code"] == "drawing_queued"
    job = result["data"]["job_id"]
    await delivered(db, workspace, "later", "orange", request_id="different-request")
    assert json.loads(await tool.ainvoke(args)) == result
    provider.assert_not_awaited()
    assert await run_generation(job, lambda task: drawing_service.generate_job(task, root=workspace.root, config=config))
    assert [ref[0] for ref in provider.await_args.args[2]] == [png("red"), png("blue")]
    assert provider.await_count == 1


async def test_an_existing_positive_message_is_never_replaced_by_the_negative_id(studio):
    from nonebot_plugin_ai_groupmate.structured_message import record_inbound

    db, workspace, provider = studio
    await delivered(db, workspace)
    await record_inbound(db, platform="qq", scope="group", session_id=workspace.session_id,
                         platform_id="123456", sender_id="bob", sender_name="Bob", reply_to_id=None,
                         parts=[{"type": "text", "text": "今天星期六"}])
    await db.commit()
    result = json.loads(await edit_tool(db, workspace).ainvoke({
        "base_image": "123456", "purpose": "local_edit", "prompt": "调暗天空",
    }))
    assert result["reason_code"] == "reference_not_found"
    assert result["data"]["role"] == "base"
    provider.assert_not_awaited()


async def test_new_art_does_not_inherit_images_and_previous_never_crosses_scope(studio):
    db, workspace, provider = studio
    await delivered(db, workspace, "foreign", session_id="different-room")
    await delivered(db, workspace, "other-adapter", platform="elsewhere")
    await delivered(db, workspace, "dm", is_private=True)
    tool = edit_tool(db, workspace)
    missing = json.loads(await tool.ainvoke({"base_image": "previous", "prompt": "换成深色"}))
    assert missing["reason_code"] == "reference_not_found"
    assert not missing["data"]["available_artworks"]
    provider.assert_not_awaited()
    await delivered(db, workspace)
    result = json.loads(await edit_tool(db, workspace).ainvoke({"prompt": "新的图标"}))
    assert result["ok"]
    assert not provider.await_args.args[2]


async def test_multi_image_message_requires_a_base_choice_and_supports_two_roles(studio):
    from nonebot_plugin_ai_groupmate.model import MediaStorage
    from nonebot_plugin_ai_groupmate.structured_message import record_inbound

    db, workspace, provider = studio
    parts = []
    for color in ("lime", "purple"):
        name = f"{color}.png"
        (workspace.root.parent / name).write_bytes(png(color))
        media = MediaStorage(file_hash=uuid4().hex, file_path=name, description="")
        db.add(media)
        await db.flush()
        parts.append({"type": "image", "media_id": str(media.media_id)})
    await record_inbound(db, platform="qq", scope="group", session_id=workspace.session_id,
                         platform_id="sample", sender_id="bob", sender_name="Bob", reply_to_id=None, parts=parts)
    await db.commit()
    tool = edit_tool(db, workspace)
    args = {"base_image": "replied", "prompt": "把后者改成前者的画风", "purpose": "style_transfer"}
    error = json.loads(await tool.ainvoke(args))
    assert error["reason_code"] == "invalid_reference_index"
    provider.assert_not_awaited()
    result = json.loads(await tool.ainvoke({**args, "base_image_index": 2,
                                           "reference_message_ids": ["replied"], "reference_image_index": 1}))
    assert result["ok"]
    assert [item[0] for item in provider.await_args.args[2]] == [png("purple"), png("lime")]


async def test_foreground_versions_sent_separately_still_belong_to_one_turn(studio):
    db, workspace, provider = studio
    tool = edit_tool(db, workspace)
    for index in range(2):
        result = json.loads(await tool.ainvoke({"prompt": f"方案{index}"}))
        assert result["ok"]
        workspace.publish_image(result["data"]["file_id"], f"version-{index}")
    choice = json.loads(await edit_tool(db, workspace).ainvoke({"base_image": "previous", "prompt": "换成灰蓝色"}))
    assert choice["reason_code"] == "ambiguous_reference"
    assert len(choice["data"]["available_artworks"]) == 2
    assert provider.await_count == 2


async def test_artwork_catalog_failure_does_not_break_unrelated_chat(studio, monkeypatch):
    from sqlalchemy import text
    from sqlalchemy.exc import OperationalError

    from nonebot_plugin_ai_groupmate.agent.drawing_references import recent_artworks

    db, workspace, _ = studio
    with monkeypatch.context() as patch:
        patch.setattr(db, "execute", AsyncMock(side_effect=OperationalError("SELECT", {}, Exception("unavailable"))))
        assert await recent_artworks(db, workspace, "qq", background=True) == ()
    assert await db.scalar(text("SELECT 1")) == 1
    workspace.publication_directory.mkdir(parents=True, exist_ok=True)

    def unavailable():
        raise OSError("workspace not mounted")

    monkeypatch.setattr(workspace, "list", unavailable)
    assert await recent_artworks(db, workspace, "qq", background=False) == ()
