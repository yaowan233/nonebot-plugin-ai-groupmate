import json
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest
from test_image_generation import png, image_config, tool_fixture

pytestmark = pytest.mark.usefixtures("benign_drawing_reviewer")


@pytest.mark.parametrize(("purpose", "prompt", "expected", "size"), [
    ("avatar", "黑白木刻的橘猫头像", "圆形裁切", "1024x1024"),
    ("sticker", "一只无语的猫，不配字", "轮廓", "1024x1024"),
    ("phone_wallpaper", "留白的水墨山景", "时钟", "1024x1536"),
    ("desktop_wallpaper", "夏夜的海面", "图标", "1536x1024"),
    ("poster", "只写「夏日祭！」「7/20  18:00」", "文字层级", "auto"),
    ("diagram", "节点 A → B → C，别加数据", "箭头", "auto"),
    ("comic", "一张四格漫画，依次是春夏秋冬", "分格", "auto"),
    ("logo", "极简的山形标志", "缩小", "1024x1024"),
    ("product", "杯子的白底商品图", "材质", "1024x1024"),
])
async def test_layout_is_part_of_reviewed_prompt_only(monkeypatch, tmp_path, benign_drawing_reviewer, purpose, prompt, expected, size):
    from nonebot_plugin_ai_groupmate.agent import drawing_safety

    _, _, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path)
    args = {"prompt": prompt, "purpose": purpose}
    result = await tool.ainvoke(args)
    assert json.loads(result)["status"] == "succeeded"
    assert await tool.ainvoke(args) == result
    request, = provider.await_args_list
    reviewed = json.loads(benign_drawing_reviewer.ainvoke.await_args_list[0].args[0][1].content[0]["text"])["绘图描述"]
    assert reviewed.startswith(prompt)
    assert expected in reviewed
    assert request.args[1] == drawing_safety.provider_prompt(reviewed)
    assert request.kwargs == {"size": size, "transparent_background": False}


async def test_verbatim_prompt_is_not_classified_by_subject_words(monkeypatch, tmp_path):
    from nonebot_plugin_ai_groupmate.agent import drawing_safety

    _, _, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path)
    raw = "画两只举着海报的猫，左边写「头像」，右边写「手机壁纸」。\n黑白线稿，不加底色。"
    await tool.ainvoke({"prompt": raw})
    request, = provider.await_args_list
    sent = request.args[1]
    assert sent == drawing_safety.provider_prompt(raw)
    assert sent.startswith(raw)
    assert "五官" not in sent
    assert "幽默" not in sent
    assert "生理不适" in sent
    assert request.kwargs["size"] == "1024x1024"


@pytest.mark.parametrize(("purpose", "cue"), [("local_edit", "未指定"), ("style_transfer", "笔触"), ("composite", "透视")])
async def test_reference_purposes_require_inputs_and_respect_size(monkeypatch, tmp_path, purpose, cue):
    _, workspace, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path)
    args = {"prompt": "图 1 保留构图，图 2 提供配色", "purpose": purpose}
    assert json.loads(await tool.ainvoke(args))["status"] == "failed"
    provider.assert_not_awaited()
    args["reference_file_ids"] = [workspace.save(png(color), f"{color}.png").file_id for color in ("red", "blue")]
    assert json.loads(await tool.ainvoke(args))["status"] == "succeeded"
    await tool.ainvoke({**args, "size": "1024x1024"})
    default, explicit = provider.await_args_list
    assert cue in default.args[1]
    assert [item[0] for item in default.args[2]] == [png("red"), png("blue")]
    assert default.kwargs["size"] == "auto"
    assert explicit.kwargs["size"] == "1024x1024"


async def test_reference_defaults_and_transparency(monkeypatch, tmp_path):
    _, workspace, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path)
    ref = workspace.save(png(), "ref.png")
    await tool.ainvoke({"prompt": "把背景抠掉", "reference_file_ids": [ref.file_id], "transparent_background": True})
    await tool.ainvoke({"prompt": "横构图的山景", "purpose": "phone_wallpaper", "size": "1536x1024"})
    cutout, landscape = provider.await_args_list
    assert cutout.kwargs == {"size": "auto", "transparent_background": True}
    assert "透明" in cutout.args[1]
    assert landscape.kwargs["size"] == "1536x1024"
    assert "透明" not in landscape.args[1]


async def test_technical_hints_follow_the_actual_options(monkeypatch, tmp_path):
    from test_image_26 import overlay

    _, workspace, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path, image_generation_model="gpt-image-2.6-sunburst")
    assert "output_format=gif" in tool.description
    ref = workspace.save(png(), "base.png")
    markup = workspace.save(overlay(), "markup.png")
    await tool.ainvoke({"prompt": "把圈内的花改成蓝色", "purpose": "local_edit",
                        "reference_file_ids": [ref.file_id], "markup_file_id": markup.file_id})
    await tool.ainvoke({"prompt": "小鸟挥动翅膀", "output_format": "gif", "purpose": "sticker"})
    edit, animation = provider.await_args_list
    assert "标注层" in edit.args[1]
    assert "连续表现动作" not in edit.args[1]
    assert "连续表现动作" in animation.args[1]
    assert "标注层" not in animation.args[1]
    assert animation.kwargs["size"] == "auto"


@pytest.mark.parametrize("martllm", [False, True])
async def test_static_models_only_suggest_available_options(monkeypatch, tmp_path, martllm):
    from nonebot_plugin_ai_groupmate.agent.image_generation import MARTLLM_SUNBURST

    kwargs = {"image_generation_model": MARTLLM_SUNBURST} if martllm else {}
    _, _, _, _, tool, _ = tool_fixture(monkeypatch, tmp_path, **kwargs)
    # Still-only providers edit a contact sheet, but cannot generate new animations.
    assert "编辑已有动图传 output_format=gif 和 base_image=原始 GIF" in tool.description
    assert "可选 2-16 帧" not in tool.description
    assert "markup_file_id" not in tool.description
    assert ("transparent_background=true" in tool.description) == (not martllm)


async def test_guidance_cannot_replace_empty_or_truncate_long_requests(monkeypatch, tmp_path):
    from nonebot_plugin_ai_groupmate.agent import drawing_safety

    _, _, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path)
    raw = "云" * 31997 + "一只猫"
    for invalid in (" ", raw + "。"):
        assert json.loads(await tool.ainvoke({"prompt": invalid, "purpose": "poster"}))["reason_code"] == "invalid_image_arguments"
    provider.assert_not_awaited()
    await tool.ainvoke({"prompt": raw, "purpose": "poster"})
    request, = provider.await_args_list
    assert request.args[1] == drawing_safety.provider_prompt(raw)


async def test_queue_keeps_one_reviewed_layout_and_accepts_later_corrections(monkeypatch, tmp_path, benign_drawing_reviewer):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate import drawing_service
    from nonebot_plugin_ai_groupmate.agent import drawing_safety, image_generation_tools
    from nonebot_plugin_ai_groupmate.model import DrawingJob
    from nonebot_plugin_ai_groupmate.drawing_jobs import revise_queued_drawing
    from nonebot_plugin_ai_groupmate.drawing_runner import run_generation
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileWorkspace
    from nonebot_plugin_ai_groupmate.agent.image_generation import GeneratedImage

    group = uuid4().hex
    cfg = image_config()
    workspace = FileWorkspace(tmp_path, session_id=group, user_id="alice", bot_id="bot", is_private=False)
    provider = AsyncMock(return_value=GeneratedImage(png(), {}))
    monkeypatch.setattr(drawing_service, "request_image", provider)
    monkeypatch.setattr(image_generation_tools, "is_request_active", AsyncMock(return_value=True))
    async with get_session() as db:
        tool = image_generation_tools.create_image_generation_tool(
            db, group, "drawing", config=cfg, workspace=workspace, pic_dir=tmp_path,
            current_message_id="1", replied_message_id=None, current_user_id="alice", background=True, bot_id="bot", platform="qq",
        )
        result = json.loads(await tool.ainvoke({"prompt": "红色山景", "purpose": "phone_wallpaper"}))
        job_id = result["data"]["job_id"]
        job = await db.get(DrawingJob, job_id)
        assert job is not None
        assert job.size == "1024x1536"
        assert "时钟" in job.prompt
        assert job.image_options is not None
        assert "purpose" not in job.image_options
        revision = "把红色改为蓝色"
        assert await revise_queued_drawing(db, job_id, platform="qq", session_id=group, user_id="alice", is_private=False, revision=revision) == "updated"
        await db.commit()
    assert await run_generation(job_id, lambda claimed: drawing_service.generate_job(claimed, root=tmp_path, config=cfg))
    request, = provider.await_args_list
    assert benign_drawing_reviewer.ainvoke.await_count == 3
    rechecked = json.loads(benign_drawing_reviewer.ainvoke.await_args_list[1].args[0][1].content[0]["text"])["绘图描述"]
    assert rechecked.count("时钟") == 1
    assert "冲突处以本次为准" in rechecked
    assert rechecked.endswith(revision)
    assert request.args[1] == drawing_safety.provider_prompt(rechecked)
    assert request.kwargs["size"] == "1024x1536"
