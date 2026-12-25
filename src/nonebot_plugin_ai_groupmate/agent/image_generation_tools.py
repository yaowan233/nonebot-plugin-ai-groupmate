"""Generate artifacts in the same user-scoped workspace as read_file/send_file."""

import json
import asyncio
import hashlib
from uuid import uuid4
from typing import Any
from pathlib import Path

from nonebot.log import logger
from langchain_core.tools import tool
from nonebot_plugin_uninfo import SceneType, QryItrface

from . import drawing_safety
from ..model import MediaStorage
from ..config import ScopedConfig
from .animation import make_edit, reassemble
from .originals import AttachmentTask
from .web_fetch import download_public_url
from ..concurrency import suspend_reply_for_image
from ..reply_guard import is_request_active
from .tool_results import tool_failure, tool_skipped, tool_success
from ..message_trace import trace_id
from .drawing_styles import ImagePurpose, default_image_size, compose_image_prompt
from .file_workspace import FileTaskError, FileWorkspace
from .history_format import is_image_history, fallback_qq_avatar_url, published_image_file_id, load_replied_message_histories
from .image_resources import ImageResources, ImageResourceError
from ..message_rollout import message_pilot_enabled
from .image_generation import MAX_IMAGE_BYTES, MARTLLM_SUNBURST, MARTLLM_SUNBURST_EDIT, GeneratedImage, ImageGenerationError, request_image, prepare_markup, prepare_reference, image_model_for_request, resolve_image_credentials
from .drawing_references import Artwork, ImageInput, select_images, bind_deliveries, recent_artworks, reference_failure
from .structured_image_resources import read_scoped_message_images

_DRAWING_GUIDE = drawing_safety.GUIDE + """
【GPT 绘图】
- 只有要成图时才用 generate_image。只要提示词或画法建议时直接回答。找现成图走检索。指定的底图或必须照抄的文案不明确时先确认，不必追问可自由发挥的细节。
- prompt 只写相关要求，复杂画面可分行。核对主体、数量、动作、相互位置和排除项。区分画内文字和发图配文。画内原文用引号逐字写出，保留语言、标点和换行，交代位置，不添无关文字。
- 用户指定画风、要求同系列或描述详细时按要求画。要求提示词原样传入或不润色时，保留原文并省略 purpose。要求 GPT 原生画风时不另加风格词。
- 只有新作或换画风需要你选画法时，先读 load_agent_skill(skill_name="imagegen")。结合氛围选一种媒介和一两处视觉细节，独立作品尽量有变化。图解、标志、排版或局部修改直接按用途处理。
- 单张多格与多张独立成图区分开，只有明确要多张才分别生成，每轮最多 3 次。同系列保持特征一致，连续改图用上次成品，失败不自动重画。
- 按本轮意图分清底图和素材。要保留并修改的画面只填 base_image。续改上一张用 previous，指定旧版用作品编号。引用图可能只是外形或画风素材，也可能本身就是底图。不要把新上传的素材当作底图，也不要给独立新作带上旧图。
- 当前消息中的图片用 current，引用图用 replied。纯文字指令没有 current 图片。历史图用完整消息 ID（保留负号）。先核对近期作品，不确定用 view_history_image 看图。按实际顺序说明每张素材用途、修改范围和保留项。
- 修改现有 GIF 要保留动态时用 output_format="gif" 和 base_image，先用 get_original 取到原件，再传 file:文件编号。可另给外观参考。系统将联合重绘关键帧并根据原片运动逐帧合成，不能承诺每帧独立重画或完全一致。不要把预览拼图当原件。裁剪、调色、变速等精确操作优先用 transform_gif，无需绘图。
- 静态创作中，用户要求找参考图，或需要还原拿不准的角色服装、物品外形且手头缺图时，加载 web_image_tools 搜图并预览。选好后加载 file_tools，用 fetch_url(url=候选图片直链, read_preview=false) 下载原图，把返回的 file_id 放进 reference_file_ids。
  查找失败时先核对工具返回的候选、绘图记录和文件列表。仅在确认尚未提交时纠正引用；多个可能版本先问选哪张，确认原图已不可用才请对方补图。普通原创无需搜图。
"""
IMAGE_GENERATION_PROMPT = _DRAWING_GUIDE + "生成后用 send_file(as_image=true) 交付，配文放 text。若要图文穿插且有 send_ordered_message，则用 file:<file_id> 组合发送，不另发。\n"
BACKGROUND_IMAGE_PROMPT = _DRAWING_GUIDE + "普通任务完成后自动发图。仅在有 send_ordered_message 且需要图文穿插时传 defer_delivery=true，再用 drawing:<job_id> 组合发送。\n"
_generation_gate = asyncio.Semaphore(1)


def _read_reference_path(root: Path, file_path: str) -> bytes:
    try:
        return ImageResources(root).read_media(file_path, max_bytes=MAX_IMAGE_BYTES)
    except ImageResourceError as error:
        if error.code == "too_large":
            raise ImageGenerationError("invalid_reference", "参考图超过 10 MiB。") from None
        raise ImageGenerationError("reference_not_found", "参考图原文件已清理或不可访问，请重新发送。") from None


def create_image_generation_tool(db_session, session_id: str, request_id: str | None, *, config: ScopedConfig, workspace: FileWorkspace,
                                 pic_dir: Path, current_message_id: str | None, replied_message_id: str | None,
                                 current_user_id: str | None = None, group_members: list[Any] | None = None, interface: QryItrface | None = None,
                                 background: bool = False, bot_id: str = "", bot_name: str = "bot", platform: str = "", is_private: bool = False,
                                 request_text: str = "", reviewer: drawing_safety.ReviewModel | None = None,
                                 artworks: tuple[Artwork, ...] | None = None, continuation: AttachmentTask | None = None):
    config = config.model_copy(deep=True)
    results: dict[str, str] = {}
    sync_turn_id = uuid4().hex
    attempted: set[str] = set()
    review_failure: str | None = None

    async def active() -> bool:
        return request_id is None or await is_request_active(session_id, request_id)

    async def read_source(resources: ImageResources, source: ImageInput, remaining: int) -> list[bytes]:
        if source.kind == "file":
            try:
                return [await asyncio.to_thread(resources.read_file_reference, source.key, max_bytes=MAX_IMAGE_BYTES)]
            except ImageResourceError as error:
                if error.code == "not_found":
                    raise FileTaskError("file_not_found", "文件不存在、已过期或不属于当前会话。") from None
                raise
        if message_pilot_enabled(config, session_id, is_private=is_private):
            structured = await read_scoped_message_images(
                db_session, resources, session_id=session_id, platform=platform, is_private=is_private,
                message_id=source.key, max_bytes=MAX_IMAGE_BYTES, max_images=remaining, image_index=source.image_index,
            )
            if structured is not None:
                return structured
        rows = await load_replied_message_histories(db_session, session_id, source.key)
        images = [row for row in rows if is_image_history(row)]
        if source.image_index is not None:
            images = images[source.image_index - 1:source.image_index]
        if len(images) > remaining:
            raise ImageResourceError("too_many")
        data = []
        for row in images:
            media = await db_session.get(MediaStorage, row.media_id) if row.media_id is not None else None
            if published_image_file_id(row) is None and (media is None or not media.file_path):
                raise ImageResourceError("not_found")
            data.append(await asyncio.to_thread(resources.read_history, row, max_bytes=MAX_IMAGE_BYTES,
                                               allow_owned_legacy=True, media_path=media.file_path if media else None))
        return data

    @tool("generate_image")
    async def generate_image(prompt: str, reference_message_ids: list[str] | None = None, reference_file_ids: list[str] | None = None,
                             size: str | None = None, transparent_background: bool = False, reference_user_ids: list[str] | None = None,
                             defer_delivery: bool = False, reference_image_index: int | None = None,
                             complexity: str | None = None, output_format: str = "png",
                             frame_count: int | None = None, frame_duration_ms: int | None = None,
                             markup_file_id: str | None = None, size_explicit: bool = False, purpose: ImagePurpose | None = None,
                             base_image: str | None = None, base_image_index: int | None = None) -> str:
        """用 GPT 创作或修改一张图片。prompt 是独立完整的画面描述，只写绘图需要的信息。

        做头像、贴纸、手机或桌面壁纸、海报、图解、分格漫画、标志、商品图时，按成品用途传 purpose，补充构图建议。别按画内道具或文案选用途。普通创作、完整提示词或不润色时省略。
        局部改图 local_edit、迁移画风 style_transfer、合成 composite 必须传参考图。多图按实际顺序在 prompt 里编号，合计最多 4 张。
        base_image 为第1张底图，支持 previous（该用户上次成品）、作品编号、current、replied、完整消息 ID 或 file:文件编号。多图消息用 base_image_index 选一张。
        后续素材依次是 reference_file_ids（文件编号）、reference_message_ids（作品编号、消息 ID 或 current/replied）、reference_user_ids（成员头像，current 指本人，未知 ID 先查 list_members）。
        单个素材消息可用 reference_image_index 选图。所有序号从 1 开始。不要重复传入底图。
        size 可选方形 1024x1024、横向 1536x1024、竖向 1024x1536、auto。省略时按用途选择，改图默认 auto。其他比例不要承诺精确尺寸。
        """
        nonlocal review_failure, artworks
        if not await active():
            return tool_skipped("request_expired", "这轮请求已结束或取消，没有继续绘图。")
        if review_failure:
            return review_failure
        if not config.image_generation_enabled:
            return tool_failure("image_generation_disabled", "GPT 绘图尚未启用。")
        if transparent_background and config.image_generation_model in (MARTLLM_SUNBURST, MARTLLM_SUNBURST_EDIT):
            return tool_failure("invalid_image_arguments", "当前 MartLLM 绘图接口不支持透明背景。")
        if defer_delivery and not background:
            return tool_failure("deferred_unavailable", "组合绘图需要启用后台绘图。")
        prompt = prompt.strip()
        # Freeze the same selection for the whole turn, including a corrected call.
        if artworks is None and (base_image or reference_message_ids):
            artworks = await recent_artworks(db_session, workspace, platform, background=background)
        works = artworks or ()
        trace = trace_id(session_id, request_id)

        async def failed(code: str, message: str, source: str = "selection", role: str = "input") -> str:
            return await reference_failure(code, message, source=source, role=role, trace=trace,
                                           workspace=workspace, works=works)

        try:
            sources = select_images(
                works, current=current_message_id, replied=replied_message_id, base=base_image,
                base_index=base_image_index, files=reference_file_ids or [], messages=reference_message_ids or [],
                image_index=reference_image_index,
            )
            sources, corrected = await bind_deliveries(
                db_session, sources, works, platform=platform, session_id=session_id, is_private=is_private,
                current=current_message_id, replied=replied_message_id,
            )
        except ImageResourceError:
            return await failed("reference_unavailable", "无法核对原始消息。")
        except ImageGenerationError as error:
            return await failed(error.code, str(error))
        avatar_ids = list(dict.fromkeys(str(current_user_id or "") if uid == "current" else uid.strip() for uid in (reference_user_ids or [])))
        if continuation and (not base_image or not sources or avatar_ids or markup_file_id or defer_delivery or any(
                source.kind != "file" or not continuation.permits(source.key) for source in sources)):
            return tool_failure("outside_task", "只能用本次任务已取回的原件，底图传 base_image=file:文件编号。")
        has_references = bool(sources or avatar_ids)
        edit_gif = output_format == "gif" and bool(base_image)
        animation = None
        if purpose in {"local_edit", "style_transfer", "composite"} and not has_references:
            return await failed("reference_not_found", "本次编辑缺少图片。")
        if output_format == "gif" and not size_explicit:
            size = "auto"
        elif size is None:
            size = default_image_size(purpose, has_references=has_references)
        options = {key: value for key, value in {"complexity": complexity, "output_format": output_format if output_format != "png" else None,
                                                  "frame_count": frame_count, "frame_duration_ms": frame_duration_ms,
                                                  "markup_file_id": markup_file_id}.items() if value is not None}
        if edit_gif:
            if transparent_background or markup_file_id or frame_count is not None or frame_duration_ms is not None or size_explicit:
                return tool_failure("invalid_animation_options", "动图编辑保留原尺寸、帧数、时长和透明区，不传标注或新动画参数。")
            options.pop("output_format")
        if (complexity not in {None, "low", "medium", "high"} or output_format not in {"png", "gif"}
                or (output_format == "gif" and not edit_gif and (has_references or transparent_background or markup_file_id))
                or (markup_file_id is not None and (not markup_file_id or not has_references))
                or (output_format != "gif" and (frame_count is not None or frame_duration_ms is not None))
                or (frame_count is not None and (type(frame_count) is not int or not 2 <= frame_count <= 16))
                or (frame_duration_ms is not None and (type(frame_duration_ms) is not int or not 20 <= frame_duration_ms <= 2000))
                or (options and not config.image_generation_model.startswith("gpt-image-2.6-"))):
            return tool_failure("invalid_image_arguments", "当前模型或参数不支持此绘图方式。编辑已有动图须将原 GIF 传为 base_image。")
        if not prompt or len(prompt) > 32000 or size not in {"1024x1024", "1536x1024", "1024x1536", "auto"}:
            return tool_failure("invalid_image_arguments", "请提供 1 到 32000 字描述以及支持的图片尺寸。")
        if len(sources) + len(avatar_ids) > 4:
            return tool_failure("too_many_references", "每次最多使用 4 张参考图。")
        enriched = compose_image_prompt(prompt, purpose, transparent=transparent_background, animated=output_format == "gif" and not edit_gif, markup=bool(markup_file_id))
        if base_image and purpose:
            enriched += "\n第1张是要修改的底图，保留未指定改动的部分。后续图片仅按要求提供参考素材。"
        if len(enriched) <= 32000:
            prompt = enriched
        fingerprint_parts = [prompt, sources, avatar_ids, size, transparent_background]
        if edit_gif:
            fingerprint_parts.append("edit_gif")
        if options:
            fingerprint_parts.append(options)
        if defer_delivery:
            fingerprint_parts.append("deferred")
        fingerprint = hashlib.sha256(json.dumps(fingerprint_parts, ensure_ascii=False).encode()).hexdigest()
        if fingerprint in results:
            return results[fingerprint]
        if fingerprint in attempted or len(attempted) >= 3:
            return tool_failure("image_generation_limit", "本轮已尝试该绘图请求或已达到 3 次生成上限；不要自动重复生成。")
        try:
            drawing_safety.reject_obvious_request(request_text, prompt)
            _, provider_base = resolve_image_credentials(config)
            references = []
            resources = ImageResources(pic_dir, workspace)
            labels = []
            for position, source in enumerate(sources):
                label = source.label(works, current_message_id, replied_message_id)
                role = "base" if not position and base_image else "reference"
                try:
                    images = await read_source(resources, source, 4 - len(references) - len(avatar_ids))
                    if not images:
                        raise ImageResourceError("not_found")
                    if len(images) != 1 and role == "base":
                        return await failed("invalid_reference_index", "底图消息有多张图片，请用 base_image_index 选一张。", label, role)
                    if len(references) + len(images) + len(avatar_ids) > 4:
                        raise ImageResourceError("too_many")
                    for data in images:
                        if role == "base" and edit_gif:
                            animation = await asyncio.to_thread(make_edit, data)
                            data = animation.sheet
                            size = animation.size
                            prompt = animation.instruction() + "\n" + prompt
                            if len(prompt) > 32000:
                                raise FileTaskError("invalid_image_arguments", "请缩短动画编辑描述。")
                        references.append(await asyncio.to_thread(prepare_reference, data))
                        labels.append(label)
                except ImageResourceError as error:
                    code, note = {
                        "unavailable": ("reference_unavailable", "暂时无法确认参考图。"),
                        "expired": ("reference_expired", "参考图已过期。"),
                        "too_many": ("too_many_references", "图片合计超过 4 张，请缩小范围。"),
                        "too_large": ("invalid_reference", "参考图过大。"),
                    }.get(error.code, ("reference_not_found", "指定输入没有可用图片。"))
                    return await failed(code, note, label, role)
                except (ImageGenerationError, FileTaskError) as error:
                    return await failed(error.code, str(error), label, role)
            if labels or avatar_ids:
                logger.info(f"[DrawingReference] trace={trace} stage=resolved count={len(labels) + len(avatar_ids)} "
                            f"base={labels[0] if base_image else 'unset'} sources={','.join(labels)} "
                            f"avatars={len(avatar_ids)} sign_corrected={corrected}")
            # No transaction/pooled connection is held while waiting for a GPU.
            await db_session.commit()
            # Waiting for the image queue/provider must not monopolize a chat
            # worker. Resume the same request before returning to the Agent.
            async with suspend_reply_for_image():
                if avatar_ids:
                    if len(references) + len(avatar_ids) > 4:
                        raise ImageGenerationError("too_many_references", "每次最多使用 4 张参考图。")
                    members = group_members
                    if members is None and interface is not None:
                        try:
                            members = list(await interface.get_members(SceneType.GROUP, session_id))
                        except Exception:
                            raise ImageGenerationError("avatar_members_unavailable", "无法获取当前群成员，未开始绘图。") from None
                    avatar_urls = {str(member.id): getattr(getattr(member, "user", None), "avatar", None) or fallback_qq_avatar_url(str(member.id)) for member in (members or [])}
                    if current_user_id:
                        avatar_urls.setdefault(str(current_user_id), fallback_qq_avatar_url(str(current_user_id)))
                    if any(not uid or uid not in avatar_urls for uid in avatar_ids):
                        raise ImageGenerationError("unknown_avatar_member", "参考头像的成员不在当前会话中；请先确认成员 ID，未开始绘图。")
                    if any(not avatar_urls[uid] for uid in avatar_ids):
                        raise ImageGenerationError("avatar_unavailable", "无法获取该成员的头像，未开始绘图。")

                    async def fetch_avatar(uid: str) -> tuple[bytes, str, str]:
                        downloaded = await download_public_url(str(avatar_urls[uid]))
                        return await asyncio.to_thread(prepare_reference, downloaded.data)

                    loaded = await asyncio.gather(*(fetch_avatar(uid) for uid in avatar_ids), return_exceptions=True)
                    for reference in loaded:
                        if isinstance(reference, BaseException):
                            raise reference
                        references.append(reference)
                markup = None
                if markup_file_id:
                    markup_data = await asyncio.to_thread(workspace.read, markup_file_id)
                    markup = await asyncio.to_thread(prepare_markup, markup_data, references[0][0])
                model = image_model_for_request(config.image_generation_model, bool(references))
                primary = reviewer or drawing_safety.session_reviewer(config, session_id, str(current_user_id or ""), is_private)
                approval = await drawing_safety.review_request(config, prompt, references, markup, request_text=request_text, primary=primary)
                if not await active():
                    return tool_skipped("request_expired", "这轮请求已结束或取消，没有继续绘图。")
                if background:
                    if not request_id or not current_user_id or not bot_id or not platform:
                        raise ImageGenerationError("drawing_context_missing", "无法确认绘图任务的会话，未开始绘图。")
                    from ..drawing_jobs import DrawingRequest, enqueue_drawing
                    from ..drawing_service import endpoint_hash

                    reference_ids = []
                    for index, (data, suffix, mime) in enumerate(references):
                        if index == 0 and animation:
                            # Freeze the complete original, never just the preview or first frame.
                            data, suffix, mime = animation.source.data, "gif", "image/gif"
                            options["animation_edit"] = True
                        source_key = "drawing-reference:" + hashlib.sha256(
                            f"{request_id}:{fingerprint}:{index}".encode()).hexdigest()
                        artifact = await asyncio.to_thread(workspace.save, data, f"reference-{index}.{suffix}",
                                                           content_type=mime, source_key=source_key)
                        reference_ids.append(artifact.file_id)
                    if not await active():
                        return tool_skipped("request_expired", "这轮请求已结束或取消，没有继续绘图。")
                    attempted.add(fingerprint)
                    queued = await enqueue_drawing(db_session, DrawingRequest(
                        platform=platform, session_id=session_id, is_private=is_private, bot_id=bot_id,
                        bot_name=bot_name, user_id=current_user_id, request_id=request_id,
                        reply_to_id=current_message_id, fingerprint=fingerprint, prompt=prompt,
                        reference_file_ids=tuple(reference_ids), size=size,
                        transparent_background=transparent_background, model=model,
                        quality=config.image_generation_quality, endpoint_hash=endpoint_hash(provider_base), deferred=defer_delivery,
                        image_options={**options, "review_digest": approval, "review_subscription": primary.subscription},
                    ))
                    await db_session.commit()
                    if queued.status not in {"held", "queued", "running", "generated", "delivering", "completed"}:
                        return tool_failure("drawing_job_unavailable", "该绘图任务已结束或结果未知，请勿自动重复生成。",
                                            data={"job_id": queued.job_id, "job_status": queued.status})
                    logger.info(f"[MessageTrace] trace={trace_id(session_id, request_id)} stage=drawing_queued job={queued.job_id}")
                    result = tool_success("drawing_queued", "绘图待组合，请用 send_ordered_message 提交整条排版。" if defer_delivery else "绘图任务已提交，完成后会自动发送图片。",
                                          data={"job_id": queued.job_id, "job_status": queued.status})
                    results[fingerprint] = result
                    return result
                async with _generation_gate:
                    if not await active():
                        return tool_skipped("request_expired", "这轮请求已结束或取消，没有继续绘图。")
                    attempted.add(fingerprint)
                    request_options = {k: v for k, v in options.items() if k != "markup_file_id"}
                    if markup is not None:
                        request_options["markup"] = markup
                    generated = await asyncio.wait_for(
                        request_image(config, drawing_safety.provider_prompt(prompt), references, size=size,
                                      transparent_background=transparent_background, **request_options),
                        timeout=config.image_generation_timeout_seconds,
                    )
                if animation:
                    generated = GeneratedImage(await asyncio.to_thread(reassemble, animation, generated.data), generated.usage, "gif")
                await drawing_safety.review_result(config, generated, primary=primary)
                if not await active():
                    return tool_skipped("request_expired", "这轮请求已结束，未交付绘图。")
            artifact = await asyncio.to_thread(workspace.save, generated.data, f"gpt-image.{generated.output_format}",
                                               content_type=f"image/{generated.output_format}",
                                               source_key=f"drawing-sync:{platform}:{sync_turn_id}:{uuid4().hex}")
            if continuation:
                continuation.outputs.add(artifact.file_id)
            result = tool_success("image_generated", "图已经生成并保存，还没发出去；用 send_file(as_image=true) 发给对方，不用重新生成。", data={**artifact.public(), "model": model, "usage": generated.usage})
            results[fingerprint] = result
            return result
        except drawing_safety.DrawingReviewError as error:
            review_failure = tool_failure(error.code, f"{error} 请勿自动重试或换工具绕过。")
            return review_failure
        except (ImageGenerationError, FileTaskError) as error:
            return tool_failure(error.code, str(error))
        except TimeoutError:
            return tool_failure("image_timeout", "绘图等待超时，服务端可能已计费；请勿自动重复生成。")

    if background:
        generate_image.description += "\n后台完成后自动发图。只有用 send_ordered_message 组合发送才设 defer_delivery=true。"
    else:
        generate_image.description += "\n返回 file_id，可用 send_file(as_image=true) 交付，不支持 defer_delivery。"
    if config.image_generation_model in (MARTLLM_SUNBURST, MARTLLM_SUNBURST_EDIT):
        generate_image.description += "\n当前接口支持静态图，不支持透明背景、动态 GIF 或标注层。"
    else:
        generate_image.description += "\n需要真正透明背景时用 transparent_background=true。"
        if config.image_generation_model.startswith("gpt-image-2.6-"):
            generate_image.description += (
                "\n可选 complexity=low/medium/high。动态 GIF 传 output_format=gif，写清动作过程，不能用参考图或透明背景。"
                "默认自动尺寸，仅明确要求具体像素时传 size 和 size_explicit=true。可选 2-16 帧和每帧 20-2000 毫秒。"
                "\n标注修改需原图及单独的同尺寸透明 PNG 标注层，传 markup_file_id。"
            )
        else:
            generate_image.description += "\n当前仅支持静态图，不支持动态 GIF、标注层或 complexity。"
    generate_image.description += ("\n以上动图限制仅指新建。编辑已有动图传 output_format=gif 和 base_image=原始 GIF，"
                                   "可另传参考图。不传尺寸帧数，自动逐帧合成，保留原时序。")
    generate_image.metadata = {"image_generation_timeout_seconds": config.image_generation_timeout_seconds + 35}
    return generate_image
