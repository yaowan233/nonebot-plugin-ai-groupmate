import io
import json
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from test_file_tools import toolset, workspace
from test_image_generation import image_config, tool_fixture

pytestmark = pytest.mark.usefixtures("benign_drawing_reviewer")


def animation(count=12, *, loop=None):
    frames = []
    for i in range(count):
        frame = Image.new("RGBA", (48, 36), (0, 0, 0, 0))
        frame.paste((25 + i * 10, 150, 35, 255), (2 + i, 5, 20 + i, 31))
        frames.append(frame)
    out = io.BytesIO()
    frames[0].save(out, "GIF", save_all=True, append_images=frames[1:], duration=[30 + (i % 3) * 10 for i in range(count)],
                   disposal=2, **({"loop": loop} if loop is not None else {}))
    return out.getvalue()


@pytest.mark.parametrize("loop", [None, 0, 3])
async def test_transform_keeps_delays_alpha_and_identical_frames(tmp_path, loop):
    from nonebot_plugin_ai_groupmate.agent.animation import timeline

    files = workspace(tmp_path)
    source = files.save(animation(loop=loop), "no-suffix")
    result = json.loads(await toolset(tmp_path)["transform_gif"].ainvoke({"file_id": source.file_id, "mirror": True, "hue": 110}))
    assert result["reason_code"] == "gif_edited"
    out = timeline(files.read(result["data"]["file_id"]))
    before = timeline(files.read(source.file_id))
    assert out.delays == before.delays
    assert out.loop == loop
    assert out.size == before.size
    for original, edited in zip(before.frames(), out.frames(), strict=True):
        assert edited.getchannel("A").tobytes() == original.getchannel("A").transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()
        assert edited.convert("RGB").tobytes() != original.convert("RGB").tobytes()
    cropped = json.loads(await toolset(tmp_path)["transform_gif"].ainvoke({"file_id": source.file_id, "crop": [36, 0, 46, 10], "speed": 2}))
    assert cropped["data"]["frame_count"] == 12
    assert cropped["data"]["width"] == 10
    assert cropped["data"]["duration_ms"] < sum(out.delays)


async def test_repaint_rejects_static_or_bad_grid_and_does_not_repeat_charge(monkeypatch, tmp_path):
    from test_image_generation import png

    _, files, _, provider, generate, _ = tool_fixture(monkeypatch, tmp_path)
    inputs = {"output_format": "gif", "prompt": "change the fabric"}
    static = files.save(png(), "looks.gif")
    rejected = json.loads(await generate.ainvoke({**inputs, "base_image": "file:" + static.file_id}))
    assert not rejected["ok"]
    provider.assert_not_awaited()
    original = files.save(animation(), "cloth.gif")
    args = {**inputs, "base_image": "file:" + original.file_id}
    result = json.loads(await generate.ainvoke(args))
    assert result["reason_code"] == "animation_grid_invalid"
    assert not json.loads(await generate.ainvoke(args))["ok"]
    provider.assert_awaited_once()
    assert len(files.list()) == 2


def provider_sheet(config, prompt, references, **options):
    from nonebot_plugin_ai_groupmate.agent.image_generation import GeneratedImage

    assert "关键帧" in prompt
    assert options.get("output_format", "png") == "png"
    assert references[0][1] == "png"
    with Image.open(io.BytesIO(references[0][0])) as im:
        assert im.size == tuple(map(int, options["size"].split("x")))
        red, green, blue = im.split()
        # Change every tile but retain the magenta gutters.
        out = io.BytesIO()
        Image.merge("RGB", (blue, green, red)).save(out, "PNG")
    return GeneratedImage(out.getvalue(), {})


async def test_repaint_assembles_every_frame_before_review_and_returns_a_gif(monkeypatch, tmp_path):
    from nonebot_plugin_ai_groupmate.agent.animation import timeline

    module, files, _, provider, generate, _ = tool_fixture(monkeypatch, tmp_path)
    checked = AsyncMock()
    monkeypatch.setattr(module.drawing_safety, "review_result", checked)
    provider.side_effect = provider_sheet
    raw = animation(loop=1)
    original = files.save(raw, "colours.gif")
    args = {"prompt": "swap red and blue", "output_format": "gif", "base_image": "file:" + original.file_id}
    result = json.loads(await generate.ainvoke(args))
    assert result["ok"], result
    artifact = files.get(result["data"]["file_id"])
    assert artifact.content_type == "image/gif"
    data = files.read(artifact.file_id)
    assert files.read(original.file_id) == raw
    assert timeline(data).delays == timeline(raw).delays
    assert checked.await_args is not None
    assert checked.await_args.args[1].data == data
    for i, frame in enumerate(timeline(data).frames()):
        pixel = frame.getpixel((12 + i, 15))
        assert isinstance(pixel, tuple)
        r, _, b, a = pixel
        assert abs(b - (25 + i * 10)) < 15
        assert abs(r - 35) < 15
        assert a == 255
    assert json.loads(await generate.ainvoke(args)) == result
    provider.assert_awaited_once()


async def test_background_job_freezes_original_and_never_publishes_sheet(monkeypatch, tmp_path):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate import drawing_service as service
    from nonebot_plugin_ai_groupmate.agent import image_generation_tools
    from nonebot_plugin_ai_groupmate.model import DrawingJob
    from nonebot_plugin_ai_groupmate.drawing_runner import run_generation
    from nonebot_plugin_ai_groupmate.agent.animation import timeline

    group = f"animation-{uuid4()}"
    cfg = image_config(image_generation_model="gpt-image-2.6-sunburst")
    files = workspace(tmp_path, session_id=group, user_id="alice")
    source = animation(4, loop=2)
    uploaded = files.save(source, "real.gif")
    monkeypatch.setattr(image_generation_tools, "is_request_active", AsyncMock(return_value=True))
    provider = AsyncMock(side_effect=provider_sheet)
    monkeypatch.setattr(service, "request_image", provider)
    async with get_session() as db:
        generate = image_generation_tools.create_image_generation_tool(
            db, group, "request-1", config=cfg, workspace=files, pic_dir=tmp_path,
            current_message_id="user-message", replied_message_id=None, current_user_id="alice",
            background=True, bot_id="bot", bot_name="miyuki", platform="qq", is_private=False)
        result = json.loads(await generate.ainvoke({"prompt": "swap red and blue", "output_format": "gif", "base_image": "file:" + uploaded.file_id}))
        assert result["reason_code"] == "drawing_queued", result
        jid = result["data"]["job_id"]
        job = await db.get(DrawingJob, jid)
        assert job is not None
        assert job.image_options is not None
        assert job.image_options["animation_edit"]
        assert files.read(job.reference_file_ids[0]) == source
    assert await run_generation(jid, lambda job: service.generate_job(job, root=tmp_path, config=cfg))
    async with get_session() as db:
        done = await db.get(DrawingJob, jid)
        assert done is not None
        assert done.result_file_id is not None
        assert timeline(files.read(done.result_file_id)).info() == timeline(source).info()
        assert files.get(done.result_file_id).name.endswith(".gif")
    provider.assert_awaited_once()


async def test_long_edit_review_includes_every_frame_and_last_partial_sheet(benign_drawing_reviewer):
    import base64

    from nonebot_plugin_ai_groupmate.agent.drawing_safety import review_result
    from nonebot_plugin_ai_groupmate.agent.image_generation import GeneratedImage

    frames = [Image.new("RGB", (24, 24), (i * 5, 20, 10)) for i in range(35)]
    output = io.BytesIO()
    frames[0].save(output, "GIF", save_all=True, append_images=frames[1:], duration=70)
    await review_result(image_config(), GeneratedImage(output.getvalue(), {}, "gif"))
    tiles = benign_drawing_reviewer.ainvoke.await_args.args[0][1].content[1:]
    assert len(tiles) == 3
    for page, block in enumerate(tiles):
        with Image.open(io.BytesIO(base64.b64decode(block["image_url"]["url"].split(",")[1]))) as sheet:
            for j in range(16 if page < 2 else 3):
                pixel = sheet.getpixel((j % 4 * 24 + 12, j // 4 * 24 + 12))
                assert isinstance(pixel, tuple)
                assert abs(pixel[0] - (page * 16 + j) * 5) <= 5
