"""Decode DNGs in a short-lived worker. Only a metadata-free JPEG leaves the worker."""

from __future__ import annotations

import io
import os
import sys
import struct
import subprocess
from typing import TYPE_CHECKING
from pathlib import Path
from threading import Lock

if TYPE_CHECKING:
    import rawpy
    from PIL import Image

MAX_DNG_BYTES = 64 * 1024 * 1024
_TIMEOUT = 15
_decode_lock = Lock()


def is_dng(data: bytes) -> bool:
    """Check TIFF IFD0 for DNGVersion without loading arbitrary metadata or following offsets."""
    if len(data) < 10 or data[:4] not in (b"II*\0", b"MM\0*"):
        return False
    order = "<" if data[:2] == b"II" else ">"
    start = struct.unpack_from(order + "I", data, 4)[0]
    if not 8 <= start <= len(data) - 2:
        return False
    count = struct.unpack_from(order + "H", data, start)[0]
    end = start + 2 + count * 12
    if end > len(data):
        return False
    # DNGVersion (50706) is an inline BYTE[4], not a pointer to the version.
    tag = struct.pack(order + "HHI", 50706, 1, 4)
    return any(data.startswith(tag, offset) for offset in range(start + 2, end, 12))


def render_dng(data: bytes, *, max_side: int, max_pixels: int) -> bytes:
    if len(data) > MAX_DNG_BYTES:
        raise ValueError("DNG exceeds the byte limit")
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR") if k in os.environ}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    # Keep native decoders out of the bot process and avoid simultaneous full-size RAW buffers.
    with _decode_lock:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(max_side), str(max_pixels)],
                input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=_TIMEOUT, env=env,
            )
        except subprocess.TimeoutExpired:
            raise ValueError("DNG decode timed out") from None
    if result.returncode or not result.stdout.startswith(b"\xff\xd8") or not result.stdout.endswith(b"\xff\xd9"):
        raise ValueError("DNG decode failed")
    return result.stdout


def _embedded(raw: rawpy.RawPy, max_side: int, max_pixels: int) -> Image.Image | None:
    import rawpy
    from PIL import Image, ImageOps

    try:
        thumb = raw.extract_thumb().data
        if isinstance(thumb, bytes):
            image = Image.open(io.BytesIO(thumb), formats=["JPEG"])
        else:
            image = Image.fromarray(thumb)
        with image:
            # A tiny camera icon loses detail. Develop the sensor data in that case.
            if (max(image.size) < min(1024, max_side, max(raw.sizes.width, raw.sizes.height))
                    or image.width * image.height > max_pixels):
                return None
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            if image.getexif().get(274, 1) != 1:
                return ImageOps.exif_transpose(image)
            rotation = {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90, 6: Image.Transpose.ROTATE_270}
            return image.transpose(rotation[raw.sizes.flip]) if raw.sizes.flip in rotation else image.copy()
    except (rawpy.LibRawNonFatalError, OSError, ValueError, EOFError, SyntaxError, Image.DecompressionBombError):
        return None


def _render(data: bytes, max_side: int, max_pixels: int) -> bytes:
    import rawpy
    from PIL import Image

    with rawpy.imread(io.BytesIO(data)) as raw:
        width, height = raw.sizes.raw_width, raw.sizes.raw_height
        if not 0 < width * height <= max_pixels:
            raise ValueError("DNG exceeds the pixel limit")
        photo = _embedded(raw, max_side, max_pixels)
        if photo is None:
            pixels = raw.postprocess(half_size=max(width, height) >= 2 * max_side, use_camera_wb=True, output_bps=8)
            photo = Image.fromarray(pixels)
    photo.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    photo.convert("RGB").save(out, format="JPEG", quality=90, optimize=True)
    return out.getvalue()


if __name__ == "__main__":
    if sys.platform == "linux":
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        limit = 1536 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    sys.stdout.buffer.write(_render(sys.stdin.buffer.read(MAX_DNG_BYTES), int(sys.argv[1]), int(sys.argv[2])))
