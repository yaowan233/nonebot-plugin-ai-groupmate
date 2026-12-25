"""Edit the actual playback frames. Only the contact sheet goes to the still-image provider."""

import math
from io import BytesIO
from threading import Lock
from dataclasses import dataclass
from collections.abc import Iterator

import numpy as np
from PIL import Image, GifImagePlugin

from .file_workspace import MAX_FILE_BYTES, FileTaskError

MAX_FRAMES = 300
MAX_PIXELS = 24_000_000
MAX_FRAME = 2_000_000
GUTTER = 8
_encoding = Lock()
_RESAMPLE = Image.Resampling.LANCZOS


@dataclass(frozen=True)
class Timeline:
    data: bytes
    size: tuple[int, int]
    delays: tuple[int, ...]
    loop: int | None
    keys: tuple[int, ...]

    def info(self) -> dict:
        return {"width": self.size[0], "height": self.size[1], "frame_count": len(self.delays),
                "duration_ms": sum(self.delays), "loop": self.loop}

    def frames(self) -> Iterator[Image.Image]:
        with Image.open(BytesIO(self.data)) as im:
            for index in range(len(self.delays)):
                im.seek(index)
                yield im.convert("RGBA")


def _pick_keys(distances: list[float]) -> tuple[int, ...]:
    # Divide motion, not just time. Also cover long holds and both endpoints.
    n = len(distances)
    if n <= 9:
        return tuple(range(n))
    cumulative = np.cumsum(distances)
    keys = [0]
    for i in range(1, 8):
        pos = int(np.argmin(np.abs(cumulative - cumulative[-1] * i / 8)))
        keys.append(min(max(keys[-1] + 1, pos), n - (9 - i)))
    return (*keys, n - 1)


def timeline(data: bytes) -> Timeline:
    if not data or len(data) > MAX_FILE_BYTES:
        raise FileTaskError("invalid_animation", "原件为空或超过 10 MiB。")
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format != "GIF":
                raise FileTaskError("invalid_animation", "请选取原始 GIF 文件，静态预览不能还原动画。")
            size = im.size
            loop = im.info.get("loop")
            delays: list[int] = []
            distances: list[float] = []
            last = None
            for i in range(MAX_FRAMES + 1):
                try:
                    im.seek(i)
                except EOFError:
                    break
                pixels = im.width * im.height
                if im.size != size or max(size) >= 32767 or pixels > MAX_FRAME or (i + 1) * pixels > MAX_PIXELS or i >= MAX_FRAMES:
                    raise FileTaskError("animation_too_large", "动画超过处理上限（300 帧、单帧 200 万、累计 2400 万像素）。请缩短或缩小后再改。")
                frame = im.convert("RGBA")
                sample = np.asarray(frame.resize((48, 48)), dtype=np.float32)
                distances.append(0 if last is None else 1 + float(np.mean(np.abs(sample - last))))
                last = sample
                delays.append(int(im.info.get("duration", 0)))
            if len(delays) < 2:
                raise FileTaskError("not_animated", "原件只有一帧，无法按动图修改。")
            return Timeline(data, size, tuple(delays), loop, _pick_keys(distances))
    except FileTaskError:
        raise
    except (ValueError, OSError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise FileTaskError("invalid_animation", "无法解码完整 GIF。") from exc


@dataclass(frozen=True)
class AnimationEdit:
    source: Timeline
    sheet: bytes
    columns: int
    rows: int
    size: str

    def instruction(self) -> str:
        return (f"首图是严格对齐的动画关键帧表，{self.columns}列×{self.rows}行，按从左到右、从上到下的顺序。"
                "按原网格逐格修改所有帧，保持原画布比例、每格边缘的纯洋红分隔线、原有构图、相机、动作、表情和时间顺序。"
                "各格中同一个主体的外观、颜色、比例和画风一致。不要合并、增减、移动格子或添加文字和编号。仅输出编辑后的完整帧表。")


def make_edit(data: bytes) -> AnimationEdit:
    source = timeline(data)
    width, height = source.size
    n = len(source.keys)
    # Exact factors keep the provider from inventing content in an empty cell.
    grid = [(c, n // c) for c in range(1, n + 1) if n % c == 0]
    cols, rows, w, h = min(
        ((c, r, w, h) for c, r in grid for w, h in ((1024, 1024), (1024, 1536), (1536, 1024))),
        key=lambda dims: abs(math.log(width * dims[0] * dims[3] / (height * dims[1] * dims[2]))) + .09 * abs(dims[0] - dims[1]),
    )
    sheet = Image.new("RGB", (w, h), (255, 0, 255))
    for i, frame in enumerate(source.frames()):
        if i not in source.keys:
            continue
        y, x = divmod(source.keys.index(i), cols)
        left, top, right, bottom = _box(sheet.size, x, y, cols, rows, GUTTER)
        tile = Image.new("RGB", frame.size, "white")
        tile.paste(frame, mask=frame.getchannel("A"))
        sheet.paste(tile.resize((right - left, bottom - top), _RESAMPLE), (left, top))
    out = BytesIO()
    sheet.save(out, "PNG")
    return AnimationEdit(source, out.getvalue(), cols, rows, f"{w}x{h}")


def _box(size: tuple[int, int], x: int, y: int, cols: int, rows: int, pad: int):
    w, h = size
    return (round(x * w / cols) + pad, round(y * h / rows) + pad,
            round((x + 1) * w / cols) - pad, round((y + 1) * h / rows) - pad)


def _cells(coverage: np.ndarray, count: int) -> list[tuple[int, int]]:
    # Locate actual separators after a provider resize. Never slice a single still
    # into arbitrary pieces if the model ignored or rearranged the grid.
    solid = np.flatnonzero(coverage > .65)
    lines = [line for line in np.split(solid, np.where(np.diff(solid) > 1)[0] + 1) if len(line)]
    length = len(coverage)
    step = length / count
    if (len(lines) != count + 1 or any(abs(float(line.mean()) - i * step) > step * .12
                                       or len(line) > step * .24 for i, line in enumerate(lines))):
        raise FileTaskError("animation_grid_invalid", "重绘结果未保持帧表布局，已停止合成，没有发送拼图。")
    return [(int(a[-1]) + 3, int(b[0]) - 2) for a, b in zip(lines, lines[1:])]


def _tiles(plan: AnimationEdit, edited: bytes) -> Iterator[np.ndarray]:
    with Image.open(BytesIO(edited)) as im:
        if im.width * im.height > 6_000_000 or im.width < 64 * plan.columns or im.height < 64 * plan.rows:
            raise FileTaskError("animation_grid_invalid", "重绘帧表尺寸无效。")
        rgb = im.convert("RGB")
        r, g, b = np.asarray(rgb).transpose(2, 0, 1)
        mask = (r > 175) & (g < 95) & (b > 175)
        cols = _cells(mask.mean(axis=0), plan.columns)
        rows = _cells(mask.mean(axis=1), plan.rows)
        for top, bottom in rows:
            for left, right in cols:
                yield np.asarray(rgb.crop((left, top, right, bottom)).resize(plan.source.size, _RESAMPLE))


def _align(frame: np.ndarray, anchor: np.ndarray, tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Dense backwards correspondence comes from the *source* animation. Use the
    # original colours to discount occluded pixels and newly exposed surfaces.
    import cv2

    h, w = frame.shape[:2]
    scale = min(1.0, 480 / max(h, w))
    flow_size = (max(8, round(w * scale)), max(8, round(h * scale)))

    def gray(img):
        return cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), flow_size, interpolation=cv2.INTER_AREA)

    initial = np.empty((flow_size[1], flow_size[0], 2), dtype=np.float32)
    flow = cv2.calcOpticalFlowFarneback(gray(frame), gray(anchor), initial, .5, 4, 17, 4, 5, 1.2, 0)
    flow = cv2.resize(flow, (w, h))
    flow[:, :, 0] = flow[:, :, 0] * (w / flow_size[0]) + np.arange(w, dtype=np.float32)
    flow[:, :, 1] = flow[:, :, 1] * (h / flow_size[1]) + np.arange(h, dtype=np.float32)[:, None]

    def sample(img):
        return cv2.remap(img, flow[:, :, 0], flow[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    delta = frame.astype(np.float32) - sample(anchor)
    error = cv2.GaussianBlur(np.abs(delta).mean(axis=2), (7, 7), 0)[:, :, None]
    # Keep small newly visible details from the actual frame. Avoid reintroducing
    # the old appearance at occlusions or bleeding across edges.
    return sample(tile) + delta * (.45 / (1 + error / 10)), 1 / (1 + (error / 20) ** 2)


def _redrawn(plan: AnimationEdit, edited: bytes) -> Iterator[Image.Image]:
    source = plan.source
    tiles = _tiles(plan, edited)
    anchors = ((i, np.asarray(frame.convert("RGB")), next(tiles)) for i, frame in enumerate(source.frames()) if i in source.keys)
    left, a, start = next(anchors)
    right, b, end = next(anchors)
    for i, original in enumerate(source.frames()):
        if i > right:
            left, a, start = right, b, end
            right, b, end = next(anchors)
        if i in (left, right):
            frame = Image.fromarray(start if i == left else end)
        else:
            rgb = np.asarray(original.convert("RGB"))
            fa, wa = _align(rgb, a, start)
            fb, wb = _align(rgb, b, end)
            wa *= (right - i) ** 2
            wb *= (i - left) ** 2
            values = (fa * wa + fb * wb) / (wa + wb)
            frame = Image.fromarray(values.clip(0, 255).astype(np.uint8))
        frame.putalpha(original.getchannel("A"))
        yield frame


def encode(source: Timeline, frames: Iterator[Image.Image], *, speed: float = 1.0) -> bytes:
    """Write full frames incrementally. Pillow save_all merges consecutive duplicates."""
    # Bound peak memory even when a cancelled async caller leaves its worker running.
    with _encoding:
        return _write_frames(source, frames, speed)


def _write_frames(source: Timeline, frames: Iterator[Image.Image], speed: float) -> bytes:
    stream = BytesIO()
    info = {"version": b"GIF89a", "transparency": 255, "background": 255}
    if source.loop is not None:
        info["loop"] = source.loop
    for index, (rgba, delay) in enumerate(zip(frames, source.delays, strict=True)):
        pal = rgba.convert("RGB").quantize(255)
        pal.paste(255, mask=rgba.getchannel("A").point([255] * 128 + [0] * 128))
        if index == 0:
            header, _ = GifImagePlugin.getheader(pal, info=dict(info))
            stream.writelines(header)
        duration = delay if speed == 1 else min(655350, max(10, round(delay / speed / 10) * 10))
        stream.writelines(GifImagePlugin.getdata(pal, duration=duration, disposal=2, transparency=255,
                                                include_color_table=index > 0))
        if stream.tell() >= MAX_FILE_BYTES:
            raise FileTaskError("file_too_large", "合成结果超过 10 MiB，请减小尺寸或缩短动画。")
    stream.write(b";")
    return stream.getvalue()


def reassemble(plan: AnimationEdit, edited: bytes) -> bytes:
    import cv2

    try:
        return encode(plan.source, _redrawn(plan, edited))
    except FileTaskError:
        raise
    except (OSError, ValueError, RuntimeError, cv2.error, Image.DecompressionBombError) as exc:
        raise FileTaskError("animation_edit_failed", "无法解析编辑后的帧表，未交付动图。") from exc


def transform(data: bytes, *, crop: list[int] | None, width: int | None, mirror: bool, speed: float,
              hue: float, saturation: float, brightness: float, contrast: float, start: int, end: int | None) -> bytes:
    """Apply geometry consistently and colour adjustments to a selected playback interval."""
    from PIL import ImageEnhance

    source = timeline(data)
    w, h = source.size
    if crop is not None:
        if len(crop) != 4 or not 0 <= crop[0] < crop[2] <= w or not 0 <= crop[1] < crop[3] <= h:
            raise FileTaskError("invalid_crop", "裁剪范围应为原图内的 [左,上,右,下] 像素坐标。")
        w, h = crop[2] - crop[0], crop[3] - crop[1]
    if width is not None:
        if not 1 <= width <= w:
            raise FileTaskError("invalid_width", "目标宽度须为正且不能超过裁剪后的原宽。")
        w, h = width, max(1, round(h * width / w))
    stop = len(source.delays) if end is None else end
    if (not 0 <= start < stop <= len(source.delays) or not .1 <= speed <= 10 or not -360 <= hue <= 360
            or not all(0 <= x <= 4 for x in (saturation, brightness, contrast))):
        raise FileTaskError("invalid_animation_options", "帧区间或变换参数超出范围。")
    if not (mirror or crop or width or speed != 1 or hue or saturation != 1 or brightness != 1 or contrast != 1):
        raise FileTaskError("missing_edit", "请指定实际需要的修改。")

    def frames():
        for i, frame in enumerate(source.frames()):
            if crop:
                frame = frame.crop((crop[0], crop[1], crop[2], crop[3]))
            if width:
                frame = frame.resize((w, h), _RESAMPLE)
            if mirror:
                frame = frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if start <= i < stop:
                alpha = frame.getchannel("A")
                if hue:
                    channels = frame.convert("RGB").convert("HSV").split()
                    shifted = channels[0].point([(val + round(hue * 256 / 360)) % 256 for val in range(256)])
                    frame = Image.merge("HSV", (shifted, *channels[1:])).convert("RGB")
                for effect, value in ((ImageEnhance.Color, saturation), (ImageEnhance.Brightness, brightness), (ImageEnhance.Contrast, contrast)):
                    if value != 1:
                        frame = effect(frame).enhance(value)
                frame.putalpha(alpha)
            yield frame

    return encode(source, frames(), speed=speed)
