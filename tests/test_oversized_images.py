import base64
from io import BytesIO

import pytest
from PIL import Image


@pytest.fixture
def oversized_jpeg(monkeypatch):
    from nonebot_plugin_ai_groupmate import image_preparation

    # Same aspect ratio and relative pixel budget as the 10880 x 6144 chat image.
    monkeypatch.setattr(image_preparation, "MAX_IMAGE_PIXELS", 625_000)
    monkeypatch.setattr(image_preparation, "MAX_MODEL_SIDE", 256)
    output = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (1360, 768), "red").save(output, "JPEG", exif=exif)
    return output.getvalue()


async def test_oversized_jpeg_reaches_current_quote_and_history(oversized_jpeg, tmp_path):
    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.config import ScopedConfig
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileWorkspace
    from nonebot_plugin_ai_groupmate.agent.history_format import get_image_data_uri

    source = tmp_path / "old.jpg"
    source.write_bytes(oversized_jpeg)
    prompt = await agent._build_multimodal_prompt(
        "她们是谁", history=[], replied_extra=[], chat_config=ScopedConfig(chat_multimodal=True),
        image_workspace=FileWorkspace(tmp_path, session_id="large", user_id="u", bot_id="b", is_private=False),
        vision_metrics=agent.VisionRunMetrics(), structured_reply_images=[oversized_jpeg],
        structured_reply_failed=False, structured_current_images=[oversized_jpeg], structured_current_failed=False,
        structured_quote=None, quote_lookup_failed=False, reply_to_id="quoted",
        structured_messages={}, include_legacy_current_images=False,
    )
    assert isinstance(prompt, list)
    images = [block["image_url"]["url"] for block in prompt if block["type"] == "image_url"]
    assert len(images) == 2
    assert images[0] == images[1] == get_image_data_uri(source.name, pic_dir=tmp_path)
    with Image.open(BytesIO(base64.b64decode(images[0].split(",", 1)[1]))) as preview:
        assert preview.size == (145, 256)
    assert source.read_bytes() == oversized_jpeg


def test_large_ingest_resizes_before_lossy_recompression(oversized_jpeg):
    from nonebot_plugin_ai_groupmate.utils import check_and_compress_image_bytes

    compressed = check_and_compress_image_bytes(oversized_jpeg, max_size_mb=0.01)
    assert compressed is not None
    assert len(compressed) <= 0.01 * 1024 * 1024
    with Image.open(BytesIO(compressed)) as image:
        assert image.size == (145, 256)


def test_ingest_keeps_decoded_original_on_encoder_failure(monkeypatch):
    from unittest.mock import Mock

    from nonebot_plugin_ai_groupmate import utils

    output = BytesIO()
    Image.new("RGB", (32, 32), "red").save(output, "JPEG")
    original = output.getvalue()
    log = Mock()
    monkeypatch.setattr(utils, "logger", log)
    monkeypatch.setattr(Image.Image, "save", Mock(side_effect=OSError("encoder failed")))
    assert utils.check_and_compress_image_bytes(original, max_size_mb=0.0001) == original
    log.error.assert_called_once()


def test_small_file_with_too_many_pixels_is_resized_for_lens(oversized_jpeg):
    from nonebot_plugin_ai_groupmate.agent.serpapi_search import MAX_UPLOAD_BYTES, prepare_serpapi_image

    assert len(oversized_jpeg) < MAX_UPLOAD_BYTES
    data, extension, mime = prepare_serpapi_image(oversized_jpeg)
    assert (extension, mime) == ("jpg", "image/jpeg")
    assert len(data) <= MAX_UPLOAD_BYTES
    with Image.open(BytesIO(data)) as image:
        assert image.size == (145, 256)


@pytest.mark.parametrize("fmt", ["PNG", "WEBP"])
def test_oversized_still_keeps_transparency(monkeypatch, fmt):
    from nonebot_plugin_ai_groupmate import image_preparation

    monkeypatch.setattr(image_preparation, "MAX_IMAGE_PIXELS", 40_000)
    monkeypatch.setattr(image_preparation, "MAX_MODEL_SIDE", 100)
    output = BytesIO()
    Image.new("RGBA", (400, 200), (255, 0, 0, 90)).save(output, fmt)
    prepared = image_preparation.prepare_image(output.getvalue())
    assert prepared.mime_type == "image/png"
    with Image.open(BytesIO(prepared.data)) as image:
        assert image.size == (100, 50)
        assert image.getchannel("A").getextrema() == (90, 90)


@pytest.mark.parametrize("case", ["animation", "truncated", "too_large"])
def test_oversized_animation_and_unsafe_stills_stay_blocked(monkeypatch, oversized_jpeg, case):
    from nonebot_plugin_ai_groupmate import image_preparation
    from nonebot_plugin_ai_groupmate.agent.serpapi_search import prepare_serpapi_image
    from nonebot_plugin_ai_groupmate.agent.web_image_search import WebDetectionError

    if case == "animation":
        output = BytesIO()
        frames = [Image.new("RGB", (1000, 650), color) for color in ("red", "blue")]
        frames[0].save(output, "PNG", save_all=True, append_images=frames[1:])
        source = output.getvalue()
    elif case == "truncated":
        source = oversized_jpeg[:800]
    else:
        monkeypatch.setattr(image_preparation, "MAX_STILL_PIXELS", 1_000_000)
        source = oversized_jpeg

    with pytest.raises(image_preparation.ImagePreparationError):
        image_preparation.prepare_image(source)
    with pytest.raises(WebDetectionError, match="source_image_invalid"):
        prepare_serpapi_image(source)
