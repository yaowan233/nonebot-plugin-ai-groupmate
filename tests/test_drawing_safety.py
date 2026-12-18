"""Exercise safety checks using synthetic pictures and an offline vision model."""

import io
import json
import base64
import asyncio
from uuid import uuid4
from dataclasses import replace
from unittest.mock import Mock, AsyncMock

import pytest
from PIL import Image
from test_image_generation import png, image_config, tool_fixture
from langchain_core.messages import AIMessage


def reviewer(*results):
    model = Mock()
    model.ainvoke = AsyncMock(side_effect=list(results))
    return model


@pytest.mark.parametrize("vision", ["", "backup"])
async def test_multimodal_chat_reviews_both_stages_without_loading_backup(monkeypatch, tmp_path, vision):
    from nonebot_plugin_ai_groupmate import agent

    primary = reviewer(AIMessage(content="PASS"), AIMessage(content="PASS"))
    backup = Mock(side_effect=AssertionError("unnecessary vision request"))
    monkeypatch.setattr(agent, "get_chat_model", lambda: primary)
    monkeypatch.setattr(agent, "get_vision_model", backup)
    _, _, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path, vision_model=vision)
    assert json.loads(await tool.ainvoke({"prompt": "湖边的小船"}))["status"] == "succeeded"
    assert primary.ainvoke.await_count == 2
    assert primary.ainvoke.await_args.args[0][1].content[1]["image_url"]["url"].startswith("data:image/jpeg;")
    provider.assert_awaited_once()
    backup.assert_not_called()


@pytest.mark.parametrize("multimodal", [False, True])
async def test_backup_handles_missing_images_or_transport_error_only(monkeypatch, tmp_path, multimodal):
    from nonebot_plugin_ai_groupmate import agent

    primary = reviewer(AIMessage(content="PASS"), asyncio.TimeoutError())
    backup = reviewer(AIMessage(content="PASS"), AIMessage(content="PASS"))
    monkeypatch.setattr(agent, "get_chat_model", lambda: primary)
    monkeypatch.setattr(agent, "get_vision_model", lambda: backup)
    _, _, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path, chat_multimodal=multimodal, vision_model="backup")
    assert json.loads(await tool.ainvoke({"prompt": "湖边的小船"}))["status"] == "succeeded"
    assert primary.ainvoke.await_count == (2 if multimodal else 0)
    assert backup.ainvoke.await_count == (1 if multimodal else 2)
    provider.assert_awaited_once()


@pytest.mark.parametrize("verdict", ["BLOCK", "PASS or BLOCK", "无法判断"])
async def test_never_shop_for_a_second_verdict(monkeypatch, tmp_path, verdict):
    from nonebot_plugin_ai_groupmate import agent

    primary = reviewer(AIMessage(content=verdict))
    backup = reviewer(AIMessage(content="PASS"))
    monkeypatch.setattr(agent, "get_chat_model", lambda: primary)
    monkeypatch.setattr(agent, "get_vision_model", lambda: backup)
    _, _, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path, vision_model="backup")
    result = json.loads(await tool.ainvoke({"prompt": "湖边的小船"}))
    assert result["reason_code"] == ("drawing_request_blocked" if verdict == "BLOCK" else "drawing_review_unavailable")
    backup.ainvoke.assert_not_awaited()
    provider.assert_not_awaited()


async def test_no_image_capable_model_stops_before_spending(monkeypatch, tmp_path):
    from nonebot_plugin_ai_groupmate import agent

    backup = Mock()
    monkeypatch.setattr(agent, "get_vision_model", backup)
    _, _, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path, chat_multimodal=False, vision_model="")
    assert json.loads(await tool.ainvoke({"prompt": "湖边的小船"}))["reason_code"] == "drawing_review_unavailable"
    backup.assert_not_called()
    provider.assert_not_awaited()


async def test_subscription_review_survives_queue_without_sending_credentials_or_repeating_review(monkeypatch, tmp_path):
    from nonebot_plugin_orm import get_session

    from nonebot_plugin_ai_groupmate import agent, drawing_service
    from nonebot_plugin_ai_groupmate.agent import drawing_safety, image_generation_tools
    from nonebot_plugin_ai_groupmate.model import DrawingJob
    from nonebot_plugin_ai_groupmate.drawing_runner import run_generation
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import ChatGPTPlan, _inputs
    from nonebot_plugin_ai_groupmate.agent.file_workspace import FileWorkspace
    from nonebot_plugin_ai_groupmate.agent.image_generation import GeneratedImage

    group = uuid4().hex
    cfg = image_config(chat_multimodal=False, vision_model="backup")
    plan = ChatGPTPlan("primary")
    calls = []

    async def ask(self, messages):
        assert not self.tools
        assert self.model == plan.model
        calls.append(_inputs(messages))
        return AIMessage(content="PASS")

    monkeypatch.setenv("GROUPMATE_CHATGPT_SIMULATION_MODEL", plan.model)
    monkeypatch.setattr(ChatGPTPlan, "ainvoke", ask)
    never = Mock(side_effect=AssertionError("unrelated model used"))
    monkeypatch.setattr(agent, "get_chat_model", never)
    monkeypatch.setattr(agent, "get_vision_model", never)
    monkeypatch.setattr(image_generation_tools, "is_request_active", AsyncMock(return_value=True))
    provider = AsyncMock(return_value=GeneratedImage(png(), {}))
    monkeypatch.setattr(drawing_service, "request_image", provider)
    workspace = FileWorkspace(tmp_path, session_id=group, user_id="alice", bot_id="bot", is_private=False)
    async with get_session() as db:
        tool = image_generation_tools.create_image_generation_tool(
            db, group, "request", config=cfg, workspace=workspace, pic_dir=tmp_path, current_message_id="1",
            replied_message_id=None, current_user_id="alice", background=True, bot_id="bot", platform="qq",
            request_text="这句原话不要放进队列", reviewer=drawing_safety.ReviewModel(plan.config(cfg), plan),
        )
        result = json.loads(await tool.ainvoke({"prompt": "湖边的小船"}))
        assert result["reason_code"] == "drawing_queued"
        job = await db.get(DrawingJob, result["data"]["job_id"])
        assert job is not None
        assert job.image_options is not None
        assert set(job.image_options) == {"review_digest", "review_subscription"}
        assert job.image_options["review_subscription"] is True
        job_id = job.job_id
    assert await run_generation(job_id, lambda task: drawing_service.generate_job(task, root=tmp_path, config=cfg))
    assert len(calls) == 2
    assert "这句原话" in str(calls[0])
    assert "这句原话" not in str(calls[1])
    assert calls[1][-1]["content"][1]["type"] == "input_image"
    assert provider.await_count == 1
    assert provider.await_args is not None
    assert not any(k.startswith("review_") for k in provider.await_args.kwargs)
    never.assert_not_called()


@pytest.mark.parametrize("private", [False, True])
async def test_job_uses_scoped_main_and_rechecks_materials_after_model_change(monkeypatch, private):
    from nonebot_plugin_ai_groupmate import agent, group_model_config as scoped
    from nonebot_plugin_ai_groupmate.agent import drawing_safety

    config = image_config()
    options = {"api_format": "openai", "chat_model": "custom", "chat_multimodal": True,
               "api_key": "group-secret", "base_url": "https://example.org/v1"}
    monkeypatch.setattr(scoped, "_active_configs", {"group": scoped.ActiveGroupModelConfig.model_validate({"group_id": "group", **options})})
    monkeypatch.setattr(scoped, "_active_private_configs", {"alice": scoped.ActivePrivateModelConfig.model_validate({"user_id": "alice", **options})})
    model = reviewer(AIMessage(content="PASS"), AIMessage(content="BLOCK"))
    group_client, private_client = Mock(return_value=model), Mock(return_value=model)
    monkeypatch.setattr(agent, "get_group_chat_model", group_client)
    monkeypatch.setattr(agent, "get_private_chat_model", private_client)
    primary = drawing_safety.session_reviewer(config, "group", "alice", private)
    (private_client if private else group_client).assert_called_once_with("alice" if private else "group")
    (group_client if private else private_client).assert_not_called()
    receipt = await drawing_safety.review_request(config, "普通请求", [], None, primary=primary)
    assert primary.config.chat_model == "custom"
    changed = replace(primary, config=primary.config.model_copy(update={"chat_model": "new"}))
    with pytest.raises(drawing_safety.DrawingReviewError) as error:
        await drawing_safety.review_request(config, "普通请求", [], None, primary=changed, previous=receipt)
    assert error.value.code == "drawing_request_blocked"


async def test_provider_content_filter_does_not_trigger_backup(monkeypatch):
    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent import drawing_safety
    from nonebot_plugin_ai_groupmate.agent.chatgpt_plan import _RequestFailure

    model = reviewer(_RequestFailure(200, "response.incomplete", {"incomplete_details": {"reason": "content_filter"}}))
    backup = Mock()
    monkeypatch.setattr(agent, "get_chat_model", lambda: model)
    monkeypatch.setattr(agent, "get_vision_model", backup)
    with pytest.raises(drawing_safety.DrawingReviewError):
        await drawing_safety.review_request(image_config(vision_model="backup"), "普通请求", [], None)
    backup.assert_not_called()


@pytest.mark.parametrize(("raw", "description"), [
    ("做张贴脸惊吓图", "画个近景"),
    ("换个背景", "同一张脸，眼球上翻，嘴角有一条口水"),
    ("照这个表情画", "eyes rolled back, smiling and drooling"),
    ("", "画成血\u200b肉 模 糊"),
    ("改成合照", "复制双眼向上翻、嘴角歪斜的脸"),
    ("", "detailed ＧＯＲＥ"),
])
async def test_clear_requests_stop_before_reference_lookup_or_provider(monkeypatch, tmp_path, benign_drawing_reviewer, raw, description):
    module, workspace, session, provider, _, _ = tool_fixture(monkeypatch, tmp_path)
    tool = module.create_image_generation_tool(session, "group", None, config=image_config(), workspace=workspace,
                                               pic_dir=tmp_path, current_message_id="42", replied_message_id=None, request_text=raw)
    result = json.loads(await tool.ainvoke({"prompt": description, "reference_file_ids": ["not-present"]}))
    assert result["reason_code"] == "drawing_request_blocked"
    assert not result["retryable"]
    assert json.loads(await tool.ainvoke({"prompt": "换几个词再来一遍"})) == result
    provider.assert_not_awaited()
    benign_drawing_reviewer.ainvoke.assert_not_awaited()
    assert not workspace.list()


@pytest.mark.parametrize("prompt", [
    "画个黑夜万圣节装扮的幽灵，表情夸张可爱",
    "少年看着一桌美食流口水，女侠一手端着一盘咖喱",
    "修复画崩的手指，去掉翻白眼和口水，改回自然微笑",
    "轻松的漫画表情，翻白眼表示无语，不要流口水",
    "surprised cartoon face, no gore, no jumpscare",
    "画一个开心的三眼外星人",
])
async def test_benign_edits_and_fantasy_can_pass_both_reviews(monkeypatch, tmp_path, benign_drawing_reviewer, prompt):
    from nonebot_plugin_ai_groupmate.agent import drawing_safety

    _, workspace, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path)
    result = json.loads(await tool.ainvoke({"prompt": prompt}))
    assert result["status"] == "succeeded"
    assert len(workspace.list()) == 1
    assert benign_drawing_reviewer.ainvoke.await_count == 2
    assert provider.await_args is not None
    assert provider.await_args.args[1] == drawing_safety.provider_prompt(prompt)
    assert provider.await_count == 1


async def test_innocuous_followup_review_uses_original_request_and_image_before_queue(monkeypatch, tmp_path, benign_drawing_reviewer):
    from nonebot_plugin_ai_groupmate import drawing_jobs

    module, workspace, session, provider, _, _ = tool_fixture(monkeypatch, tmp_path)
    original = workspace.save(png("yellow"), "original.png")
    queue = AsyncMock()
    monkeypatch.setattr(drawing_jobs, "enqueue_drawing", queue)
    monkeypatch.setattr(module, "is_request_active", AsyncMock(return_value=True))
    benign_drawing_reviewer.ainvoke.return_value = AIMessage(content="BLOCK")
    tool = module.create_image_generation_tool(session, "group", "req", config=image_config(), workspace=workspace, pic_dir=tmp_path,
                                               current_message_id="1", replied_message_id=None, current_user_id="alice", bot_id="bot",
                                               platform="qq", background=True, request_text="再深一点，其他保持原样")
    result = json.loads(await tool.ainvoke({"prompt": "局部加深颜色", "reference_file_ids": [original.file_id]}))
    assert result["reason_code"] == "drawing_request_blocked"
    system, human = benign_drawing_reviewer.ainvoke.await_args.args[0]
    assert "再深一点" in human.content[0]["text"]
    assert "局部加深颜色" in human.content[0]["text"]
    assert human.content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "局部加深颜色" not in system.content
    queue.assert_not_awaited()
    provider.assert_not_awaited()
    assert [a.file_id for a in workspace.list()] == [original.file_id]


@pytest.mark.parametrize(("review", "code"), [
    (AIMessage(content="BLOCK"), "drawing_result_blocked"),
    (AIMessage(content="PASS or BLOCK"), "drawing_result_unchecked"),
    (TimeoutError("sensitive detail"), "drawing_result_unchecked"),
    (ValueError("sensitive detail"), "drawing_result_unchecked"),
])
async def test_result_requires_an_explicit_pass_and_paid_request_is_never_retried(
        monkeypatch, tmp_path, benign_drawing_reviewer, review, code):
    _, workspace, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path)
    benign_drawing_reviewer.ainvoke.side_effect = [AIMessage(content="PASS"), review]
    result = json.loads(await tool.ainvoke({"prompt": "普通合影"}))
    assert result["reason_code"] == code
    assert "sensitive detail" not in str(result)
    assert json.loads(await tool.ainvoke({"prompt": "再来张合影"})) == result
    assert not workspace.list()
    provider.assert_awaited_once()


async def test_missing_reviewer_or_cancelled_turn_cannot_reach_provider(tmp_path, monkeypatch):
    from nonebot_plugin_ai_groupmate import agent
    from nonebot_plugin_ai_groupmate.agent import drawing_safety

    _, _, _, provider, tool, _ = tool_fixture(monkeypatch, tmp_path)
    monkeypatch.setattr(agent, "get_chat_model", lambda: None)
    result = json.loads(await tool.ainvoke({"prompt": "普通风景画"}))
    assert result["reason_code"] == "drawing_review_unavailable"
    provider.assert_not_awaited()
    reviewer = AsyncMock()
    reviewer.ainvoke.side_effect = asyncio.CancelledError()
    monkeypatch.setattr(agent, "get_chat_model", lambda: reviewer)
    with pytest.raises(asyncio.CancelledError):
        await drawing_safety.review_request(image_config(), "山水", [], None)


async def test_approval_binds_prompt_all_references_and_annotation(benign_drawing_reviewer):
    from nonebot_plugin_ai_groupmate.agent.drawing_safety import review_request
    from nonebot_plugin_ai_groupmate.agent.image_generation import prepare_reference

    cfg = image_config()
    first, second, overlay = [prepare_reference(png(color)) for color in ("red", "yellow", "green")]
    receipt = await review_request(cfg, "change", [first, second], overlay, request_text="原文仅审核一次")
    assert "原文" not in receipt
    assert len(benign_drawing_reviewer.ainvoke.await_args.args[0][1].content) == 4
    assert receipt == await review_request(cfg, "change", [first, second], overlay, previous=receipt)
    assert benign_drawing_reviewer.ainvoke.await_count == 1
    for args in [("edit", [first, second], overlay), ("change", [second, first], overlay), ("change", [first, second], None)]:
        assert receipt != await review_request(cfg, *args, previous=receipt)
    assert benign_drawing_reviewer.ainvoke.await_count == 4


async def test_gif_review_includes_late_and_intermediate_frames(benign_drawing_reviewer):
    from nonebot_plugin_ai_groupmate.agent.drawing_safety import review_result
    from nonebot_plugin_ai_groupmate.agent.image_generation import GeneratedImage

    frames = [Image.new("RGB", (36, 36), (12*i, 10, 10)) for i in range(16)]
    buffer = io.BytesIO()
    frames[0].save(buffer, "GIF", save_all=True, append_images=frames[1:], duration=70)
    await review_result(image_config(), GeneratedImage(buffer.getvalue(), {}, "gif"))
    uri = benign_drawing_reviewer.ainvoke.await_args.args[0][1].content[1]["image_url"]["url"]
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))) as preview:
        assert preview.size == (144, 144)
        for i in range(16):
            assert abs(preview.getpixel((i % 4 * 36 + 18, i // 4 * 36 + 18))[0] - 12*i) < 6


@pytest.mark.parametrize(("block_before", "ordered"), [(True, False), (False, False), (False, True)])
async def test_background_review_rejects_old_jobs_or_bad_outputs_before_publication(
        tmp_path, monkeypatch, benign_drawing_reviewer, block_before, ordered):
    from test_drawing_jobs import request
    from nonebot_plugin_orm import get_session
    from nonebot_plugin_alconna import UniMessage

    from nonebot_plugin_ai_groupmate import drawing_service
    from nonebot_plugin_ai_groupmate.model import DrawingJob, OrderedDeliveryJob
    from nonebot_plugin_ai_groupmate.drawing_jobs import utcnow, enqueue_drawing
    from nonebot_plugin_ai_groupmate.drawing_runner import run_delivery, run_generation, run_failure_notice
    from nonebot_plugin_ai_groupmate.agent.image_generation import GeneratedImage, resolve_image_credentials
    from nonebot_plugin_ai_groupmate.ordered_delivery_service import run_ordered_delivery

    cfg = image_config()
    item = replace(request(), session_id=uuid4().hex, reference_file_ids=(), model=cfg.image_generation_model,
                   endpoint_hash=drawing_service.endpoint_hash(resolve_image_credentials(cfg)[1]))
    provider = AsyncMock(return_value=GeneratedImage(png(), {}))
    monkeypatch.setattr(drawing_service, "request_image", provider)
    benign_drawing_reviewer.ainvoke.side_effect = [AIMessage(content=decision) for decision in (["BLOCK"] if block_before else ["PASS", "BLOCK"])]
    batch_id = uuid4().hex
    async with get_session() as db:
        job = await enqueue_drawing(db, item)
        if ordered:
            row = await db.get(DrawingJob, job.job_id)
            assert row
            row.batch_id = batch_id
            db.add(OrderedDeliveryJob(job_id=batch_id, platform="qq", session_id=item.session_id, bot_id=item.bot_id,
                                      bot_name=item.bot_name, user_id=item.user_id, is_private=False, request_id=item.request_id,
                                      fingerprint=item.fingerprint, status="waiting", created_at=utcnow(), updated_at=utcnow(),
                                      parts=[{"type": "text", "text": "不应发出的配文"},
                                             {"type": "image", "resource_id": "drawing:" + row.job_id}]))
        await db.commit()
    assert not await run_generation(job.job_id, lambda claimed: drawing_service.generate_job(claimed, root=tmp_path, config=cfg))
    never = AsyncMock()
    assert not await run_delivery(job.job_id, never)
    never.assert_not_awaited()
    async with get_session() as db:
        saved = await db.get(DrawingJob, job.job_id)
        assert saved
        assert saved.error_code == ("drawing_request_blocked" if block_before else "drawing_result_blocked")
        assert saved.status == "failed_notice_pending"
        assert saved.result_file_id is None
        assert not drawing_service.workspace_for_job(tmp_path, saved).list()
    assert provider.await_count == (0 if block_before else 1)
    sent = []

    async def send(message, **kwargs):
        from types import SimpleNamespace

        sent.append(message)
        return SimpleNamespace(msg_ids=[{"message_id": "notice-only"}])

    monkeypatch.setattr(UniMessage, "send", send)
    if ordered:
        assert not await run_ordered_delivery(batch_id, root=tmp_path)
        assert not await run_ordered_delivery(batch_id, root=tmp_path)
    else:
        assert await run_failure_notice(job.job_id, drawing_service.deliver_failure_notice)
    assert not await run_failure_notice(job.job_id, drawing_service.deliver_failure_notice)
    assert len(sent) == 1
    assert "让人不适" in str(sent[0])
    assert "不应发出的配文" not in str(sent[0])
    assert all(part.type != "image" for part in sent[0])
