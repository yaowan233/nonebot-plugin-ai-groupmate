import base64
from io import BytesIO
from types import SimpleNamespace
from contextlib import nullcontext, contextmanager
from unittest.mock import Mock

import pytest
from PIL import Image


def sensor_dng() -> bytes:
    """A small uncompressed RGGB sensor image without an embedded preview."""
    from PIL.TiffImagePlugin import IFDRational, ImageFileDirectory_v2

    width, height = 96, 64
    directory = ImageFileDirectory_v2()
    for tag, value in {
        256: width, 257: height, 258: 16, 259: 1, 262: 32803, 271: "Test", 272: "Sensor",
        273: 0, 277: 1, 278: height, 279: width * height * 2, 284: 1, 33421: (2, 2),
        33422: bytes([0, 1, 1, 2]), 50706: bytes([1, 4, 0, 0]), 50707: bytes([1, 1, 0, 0]),
        50708: "Test Sensor", 50717: 1023, 50721: tuple(IFDRational(int(i % 4 == 0)) for i in range(9)),
        50778: 21,
    }.items():
        directory[tag] = value
    pixels = b"".join((100 + 8 * x).to_bytes(2, "little") for x in range(width)) * height
    return b"II*\x00\x08\x00\x00\x00" + directory.tobytes(8) + pixels


def test_sensor_only_dng_becomes_a_readable_still_at_ingest():
    from nonebot_plugin_ai_groupmate.utils import check_and_compress_image_bytes
    from nonebot_plugin_ai_groupmate.image_preparation import is_animated, image_suffix, prepare_image

    source = sensor_dng()
    stored = check_and_compress_image_bytes(source, image_format="PNG")
    assert stored is not None
    assert stored != source
    assert image_suffix(stored) == "jpg"
    assert not is_animated(source)
    with Image.open(BytesIO(stored)) as photo:
        assert photo.format == "JPEG"
        assert photo.size == (96, 64)
        assert photo.convert("L").getpixel((10, 32)) < photo.convert("L").getpixel((85, 32))
    assert prepare_image(stored).source_frames == 1


def test_legacy_dng_named_jpg_works_in_history_and_file_preview(tmp_path):
    from nonebot_plugin_ai_groupmate.agent.file_content import image_preview
    from nonebot_plugin_ai_groupmate.agent.history_format import get_image_data_uri

    source = sensor_dng()
    path = tmp_path / "legacy.jpg"
    path.write_bytes(source)
    uri = get_image_data_uri(path.name, pic_dir=tmp_path)
    assert uri is not None
    assert uri.startswith("data:image/jpeg;base64,")
    with Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as photo:
        assert photo.size == (96, 64)
    details, _ = image_preview(source)
    assert details["width"] == 96
    assert path.read_bytes() == source


def test_broken_dng_stays_out_of_storage_and_model_inputs():
    from nonebot_plugin_ai_groupmate.utils import check_and_compress_image_bytes
    from nonebot_plugin_ai_groupmate.image_preparation import ImagePreparationError, prepare_image

    broken = sensor_dng()[:360]
    assert check_and_compress_image_bytes(broken) is None
    with pytest.raises(ImagePreparationError):
        prepare_image(broken)


@pytest.mark.parametrize(("orientation", "flip"), [(6, 6), (1, 6)])
def test_embedded_preview_is_rotated_only_once_and_stripped_of_metadata(monkeypatch, orientation, flip):
    import rawpy

    from nonebot_plugin_ai_groupmate import dng

    buf = BytesIO()
    exif = Image.Exif()
    exif[274] = orientation
    exif[315] = "private camera owner"
    Image.new("RGB", (1200, 800), "green").save(buf, "JPEG", exif=exif)
    raw = SimpleNamespace(sizes=SimpleNamespace(raw_width=2400, raw_height=1600, width=2400, height=1600, flip=flip),
                          extract_thumb=lambda: SimpleNamespace(data=buf.getvalue()))
    monkeypatch.setattr(rawpy, "imread", lambda _: nullcontext(raw))
    output = dng._render(b"test", 600, 8_000_000)
    with Image.open(BytesIO(output)) as photo:
        assert photo.size == (400, 600)
        assert not photo.getexif()


@pytest.mark.parametrize("preview", [b"broken", b"small"])
def test_unusable_preview_falls_back_to_sensor(monkeypatch, preview):
    import rawpy

    from nonebot_plugin_ai_groupmate import dng

    if preview == b"small":
        buf = BytesIO()
        Image.new("RGB", (8, 8), "green").save(buf, "JPEG")
        preview = buf.getvalue()
    real_open = rawpy.imread
    @contextmanager
    def with_preview(data):
        with real_open(data) as raw:
            yield SimpleNamespace(sizes=raw.sizes, extract_thumb=lambda: SimpleNamespace(data=preview), postprocess=raw.postprocess)

    monkeypatch.setattr(rawpy, "imread", with_preview)
    rendered = dng._render(sensor_dng(), 2048, 8_000_000)
    with Image.open(BytesIO(rendered)) as photo:
        assert photo.size == (96, 64)


def test_dng_limits_and_timeout_are_local_to_one_image(monkeypatch):
    import subprocess

    from nonebot_plugin_ai_groupmate import dng
    from nonebot_plugin_ai_groupmate.utils import check_and_compress_image_bytes

    data = sensor_dng()
    worker = Mock(side_effect=subprocess.TimeoutExpired("decode", 15))
    monkeypatch.setattr(dng.subprocess, "run", worker)
    assert check_and_compress_image_bytes(data) is None
    worker.assert_called_once()
    monkeypatch.setattr(dng, "MAX_DNG_BYTES", len(data) - 1)
    assert check_and_compress_image_bytes(data) is None
    buf = BytesIO()
    Image.new("RGB", (32, 16), "blue").save(buf, "TIFF")
    assert check_and_compress_image_bytes(buf.getvalue()) == buf.getvalue()
    worker.assert_called_once()


def test_dng_sensor_budget_is_applied_before_development(monkeypatch):
    from nonebot_plugin_ai_groupmate import image_preparation

    monkeypatch.setattr(image_preparation, "MAX_STILL_PIXELS", 4096)
    with pytest.raises(image_preparation.ImagePreparationError):
        image_preparation.prepare_image(sensor_dng())
