"""Provider and transport adapters for durable drawing jobs."""

import asyncio
import hashlib
from pathlib import Path

from sqlalchemy import Select
from nonebot_plugin_orm import get_session
from nonebot_plugin_alconna import Target, UniMessage

from .agent import drawing_safety
from .model import DrawingJob, ChatHistory
from .config import ScopedConfig
from .participation import delivery_context
from .agent.delivery import PublishedImage, OutboundIdentity, send_and_finalize
from .drawing_runner import DrawingDelivery, DrawingPreflightFailed, DrawingGenerationRejected, DrawingCancelledBeforeProvider, DrawingDeliveryPreflightFailed
from .agent.animation import make_edit, reassemble
from .message_metadata import is_reliable_platform_id
from .agent.reply_tools import image_reply_rows, compose_image_reply
from .agent.file_workspace import FileTaskError, FileWorkspace
from .agent.image_generation import GeneratedImage, ImageGenerationError, request_image, prepare_markup, prepare_reference, resolve_image_credentials


def endpoint_hash(endpoint: str) -> str:
    return hashlib.sha256(endpoint.encode("utf-8")).hexdigest()


def workspace_for_job(root: Path, job: DrawingJob) -> FileWorkspace:
    return FileWorkspace(root, session_id=job.session_id, user_id=job.user_id, bot_id=job.bot_id,
                         is_private=job.is_private, peer_bot_ids=())


async def generate_job(job: DrawingJob, *, root: Path, config: ScopedConfig) -> str:
    """Load frozen references, call the configured provider once and save its output."""
    if not config.image_generation_enabled:
        raise DrawingPreflightFailed("drawing_disabled")
    cfg = config.model_copy(update={"image_generation_model": job.model, "image_generation_quality": job.quality}, deep=True)
    try:
        _, base = resolve_image_credentials(cfg)
    except (ValueError, RuntimeError) as error:
        raise DrawingPreflightFailed("provider_unavailable") from error
    if endpoint_hash(base) != job.endpoint_hash:
        raise DrawingPreflightFailed("provider_changed")
    workspace = workspace_for_job(root, job)
    references = []
    options = dict(job.image_options or {})
    animation = None
    edit_gif = options.pop("animation_edit", False)
    if edit_gif and not job.reference_file_ids:
        raise DrawingPreflightFailed("reference_unavailable")
    try:
        for file_id in job.reference_file_ids:
            data = await asyncio.to_thread(workspace.read, file_id)
            if edit_gif and not references:
                animation = await asyncio.to_thread(make_edit, data)
                data = animation.sheet
            references.append(await asyncio.to_thread(prepare_reference, data))
        markup_file_id = options.pop("markup_file_id", None)
        if markup_file_id:
            if not references:
                raise ValueError("missing original image")
            markup_data = await asyncio.to_thread(workspace.read, markup_file_id)
            options["markup"] = await asyncio.to_thread(prepare_markup, markup_data, references[0][0])
    except (OSError, ValueError) as error:
        raise DrawingPreflightFailed("reference_unavailable") from error
    primary = drawing_safety.session_reviewer(cfg, job.session_id, job.user_id, job.is_private,
                                             subscription=options.pop("review_subscription", False) is True)
    try:
        await drawing_safety.review_request(cfg, job.prompt, references, options.get("markup"),
                                            previous=options.pop("review_digest", None), primary=primary)
    except drawing_safety.DrawingReviewError as error:
        raise DrawingPreflightFailed(error.code) from error
    # Synchronous rollout groups share the same provider limit with background jobs.
    from .agent.image_generation_tools import _generation_gate
    async with _generation_gate:
        async with get_session() as db:
            status = await db.scalar(Select(DrawingJob.status).where(
                DrawingJob.job_id == job.job_id, DrawingJob.claim_token == job.claim_token,
            ))
        if status == "cancel_requested":
            raise DrawingCancelledBeforeProvider()
        if status != "running":
            raise RuntimeError("drawing claim no longer valid")
        try:
            generated = await asyncio.wait_for(
                request_image(cfg, drawing_safety.provider_prompt(job.prompt), references, size=job.size,
                              transparent_background=job.transparent_background, **options),
                timeout=cfg.image_generation_timeout_seconds,
            )
        except ImageGenerationError as error:
            if error.code in {"image_request_rejected", "image_auth_failed", "image_access_denied", "image_quota_exhausted"}:
                raise DrawingGenerationRejected(error.code) from error
            raise
    try:
        if animation:
            generated = GeneratedImage(await asyncio.to_thread(reassemble, animation, generated.data), generated.usage, "gif")
        await drawing_safety.review_result(cfg, generated, primary=primary)
    except FileTaskError as error:
        raise DrawingGenerationRejected(error.code) from error
    except drawing_safety.DrawingReviewError as error:
        raise DrawingGenerationRejected(error.code) from error
    try:
        artifact = await asyncio.to_thread(workspace.save, generated.data, f"gpt-image.{generated.output_format}",
                                           content_type=f"image/{generated.output_format}", source_key=f"drawing-job:{job.job_id}")
    except FileTaskError as error:
        code = error.code if error.code in {"workspace_full", "file_too_large"} else "drawing_save_failed"
        raise DrawingGenerationRejected(code) from error
    except OSError as error:
        raise DrawingGenerationRejected("drawing_save_failed") from error
    return artifact.file_id


async def deliver_job(job: DrawingJob, *, root: Path) -> DrawingDelivery:
    """Send to the original conversation; save history and publication after acknowledgement."""
    try:
        if not job.result_file_id:
            raise ValueError("drawing has no artifact")
        workspace = workspace_for_job(root, job)
        artifact = await asyncio.to_thread(workspace.get, job.result_file_id)
        data = await asyncio.to_thread(workspace.read, job.result_file_id)
    except (OSError, ValueError, FileTaskError) as error:
        raise DrawingDeliveryPreflightFailed("generated_image_unavailable") from error
    quoted_id = job.reply_to_id if is_reliable_platform_id(job.reply_to_id) else None
    message = compose_image_reply(UniMessage.image(raw=data), quoted_id=quoted_id)
    target = Target(id=job.session_id, private=job.is_private, self_id=job.bot_id)
    publication = PublishedImage(workspace, artifact.file_id)
    def record(message_id: str):
        return image_reply_rows(session_id=job.session_id, bot_name=job.bot_name,
                                message_id=message_id, quoted_id=quoted_id,
                                image_content=f"[图片文件] {artifact.name} file_id={artifact.file_id}")
    token = delivery_context.set(((job.bot_id, job.session_id), False) if not job.is_private else None)
    try:
        identity = OutboundIdentity(job.platform, "private" if job.is_private else "group", job.bot_id, job.bot_name, job.request_id)
        result = await send_and_finalize(None, job.session_id, message, send_options={"target": target, "fallback": False},
                                         record=record, publish=publication.publish, publication=publication.describe,
                                         outbound_identity=identity, reply_to_id=quoted_id, session_factory=get_session)
    finally:
        delivery_context.reset(token)
    warning = None if result.history_saved and result.publication_saved and result.structured_saved else "delivery_record_incomplete"
    return DrawingDelivery(result.message_id, warning)


async def deliver_failure_notice(job: DrawingJob) -> DrawingDelivery:
    """Tell the requester what happened without repeating the paid request."""
    if job.status == "notifying_failed":
        if job.error_code in drawing_safety.MESSAGES:
            content = drawing_safety.MESSAGES[job.error_code]
        elif job.error_code == "animation_grid_invalid":
            content = "重绘后的关键帧顺序或排版对不上，我没法可靠地拼回动图。这次没发图，也不会自动重画。"
        elif job.error_code == "animation_edit_failed":
            content = "收到了重绘结果，但合成 GIF 失败了。这次没有发图，我不会自动重画。"
        elif job.error_code == "reference_unavailable":
            content = "后台没能读取这次保存的参考图。原消息或工作区可能还有原件，可以继续从那里找。"
        elif job.error_code == "workspace_full":
            content = "图画好了，但工作区满了，能自动清理的旧文件不够，没能保存。我不会自动重画。"
        elif job.error_code == "file_too_large":
            content = "图画好了，但单张图片超过工作区的文件大小限制，没能保存。我不会自动重画。"
        elif job.error_code == "drawing_save_failed":
            content = "图画好了，但写入工作区时失败了。我不会自动重画。"
        elif job.error_code == "generated_image_unavailable":
            content = "图已经画好了，但图片文件现在读不到了，要不再试一次？"
        elif job.error_code == "image_request_rejected":
            content = "这次绘图请求没被服务接受，换个描述再试试？"
        elif job.error_code == "image_quota_exhausted":
            content = "绘图服务现在限流或额度不足，稍后再试试吧。"
        else:
            content = "绘图暂时用不了，等设置恢复后再试试吧。"
    else:
        content = "刚才画图中断了，我没法确认服务有没有收到；你想重试再告诉我。"
    quoted_id = job.reply_to_id if is_reliable_platform_id(job.reply_to_id) else None
    message = UniMessage.text(content)
    if quoted_id:
        message = UniMessage.reply(quoted_id) + message
    target = Target(id=job.session_id, private=job.is_private, self_id=job.bot_id)
    def record(message_id: str) -> list[ChatHistory]:
        header = f"id: {message_id}\n" + (f"回复id: {quoted_id}\n" if quoted_id else "")
        return [ChatHistory(session_id=job.session_id, user_id=job.bot_name, user_name=job.bot_name,
                            content_type="bot", content=header + content)]
    token = delivery_context.set(((job.bot_id, job.session_id), False) if not job.is_private else None)
    try:
        identity = OutboundIdentity(job.platform, "private" if job.is_private else "group", job.bot_id, job.bot_name, job.request_id)
        result = await send_and_finalize(None, job.session_id, message, send_options={"target": target, "fallback": False},
                                         record=record, outbound_identity=identity, reply_to_id=quoted_id,
                                         session_factory=get_session)
    finally:
        delivery_context.reset(token)
    return DrawingDelivery(result.message_id, None if result.history_saved and result.structured_saved else "delivery_record_incomplete")
