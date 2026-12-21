"""Responses adapter for a single operator's isolated simulation instance."""

import os
import json
import asyncio
from typing import Any
from pathlib import Path
from dataclasses import field, replace, dataclass
from collections.abc import Sequence, AsyncIterator

import httpx
from nonebot import get_driver
from pydantic import BaseModel
from httpx_sse import aconnect_sse
from nonebot.log import logger
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ToolMessage,
    SystemMessage,
    AIMessageChunk,
    message_chunk_to_message,
)
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool

from . import public_diagnostics
from ..config import ScopedConfig
from ..chatgpt_auth import RESOURCE, PlanError, plan_home, access_token
from ..group_model_config import uses_chatgpt_plan

NAMESPACE = "groupmate"


def _content(message: BaseMessage) -> str | list[dict]:
    if isinstance(message.content, str):
        return message.content
    blocks = []
    for part in message.content:
        if isinstance(part, str):
            blocks.append({"type": "input_text", "text": part})
        elif part["type"] in ("text", "input_text"):
            blocks.append({"type": "input_text", "text": part["text"]})
        elif part["type"] in ("image_url", "input_image"):
            image = part["image_url"]
            if isinstance(image, str):
                image = {"url": image}
            blocks.append(
                {"type": "input_image", "image_url": image["url"], "detail": image.get("detail", "auto")}
            )
        else:
            raise PlanError("ChatGPT 收到暂不支持的消息类型。")
    return blocks


def _inputs(messages: Sequence[BaseMessage]) -> list[dict]:
    items = []
    for message in messages:
        if isinstance(message, ToolMessage):
            items.append(
                {"type": "function_call_output", "call_id": message.tool_call_id, "output": _content(message)}
            )
        elif isinstance(message, AIMessage):
            if message.text:
                items.append({"role": "assistant", "content": message.text})
            for call in message.tool_calls:
                items.append(
                    {
                        "type": "function_call",
                        "name": call["name"],
                        "namespace": NAMESPACE,
                        "arguments": json.dumps(call["args"], ensure_ascii=False),
                        "call_id": call["id"],
                    }
                )
        elif isinstance(message, SystemMessage):
            items.append({"role": "developer", "content": message.text})
        else:
            items.append({"role": "user", "content": _content(message)})
    return items


def _result(response: dict, allowed: set[str]) -> AIMessageChunk:
    text, calls = [], []
    for item in response["output"]:
        if item["type"] == "message":
            text.extend(part["text"] for part in item["content"] if part["type"] == "output_text")
        elif item["type"] == "function_call":
            if item.get("namespace", NAMESPACE) != NAMESPACE or item["name"] not in allowed:
                raise PlanError("ChatGPT 返回了未绑定的工具。")
            args = json.loads(item["arguments"])
            if (
                not isinstance(args, dict)
                or not item.get("call_id")
                or any(c["id"] == item["call_id"] for c in calls)
            ):
                raise PlanError("ChatGPT 返回了无效的工具调用。")
            calls.append({"name": item["name"], "args": args, "id": item["call_id"], "type": "tool_call"})
    usage = response.get("usage") or {}
    total_in, total_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    return AIMessageChunk(
        content="".join(text),
        tool_calls=calls,
        response_metadata={"finish_reason": "tool_calls" if calls else "stop"},
        usage_metadata={
            "input_tokens": total_in,
            "output_tokens": total_out,
            "total_tokens": usage.get("total_tokens", total_in + total_out),
            "input_token_details": {
                "cache_read": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
            },
            "output_token_details": {},
        },
    )


_RETRY_DELAY = 0.5
_TRANSIENT_CODES = {
    "server_error", "internal_server_error", "service_unavailable", "temporarily_unavailable",
    "overloaded_error", "model_overloaded", "gateway_timeout",
}
_QUOTA_CODES = {"subscription_sharing_usage_limit_exceeded", "subscription_sharing_usage_unavailable", "insufficient_quota"}
_INCOMPLETE_REASONS = {"max_output_tokens", "max_messages", "content_filter", "steered", "reasoning_deadline_exceeded"}
_IMAGE_CODES = {
    "invalid_image", "invalid_image_format", "image_too_large", "image_file_too_large", "image_parse_error",
    "invalid_image_url", "failed_to_download_image", "invalid_base64_image", "unsupported_image_media_type",
    "image_too_small", "invalid_image_mode", "empty_image_file", "image_file_not_found",
}
_KNOWN_CODES = _TRANSIENT_CODES | _QUOTA_CODES | _IMAGE_CODES | {
    "rate_limit_exceeded", "invalid_request_error", "invalid_prompt", "context_length_exceeded",
    "model_not_found", "content_filter", "content_policy_violation", "image_content_policy_violation",
    "authentication_error", "permission_denied", "data_residency_mismatch", "vector_store_timeout",
}


def _safe_label(value: object, allowed: set[str]) -> str:
    # Even code/reason may contain untrusted text. Never log the raw event or message.
    if value is None:
        return "-"
    return value if isinstance(value, str) and value in allowed else "unknown"


class _RequestFailure(PlanError):
    def __init__(self, status: int | None, event: str, data: dict | None = None):
        self.status = status
        self.event = event
        data = data or {}
        response = data.get("response")
        if not isinstance(response, dict):
            response = {}
        error = response.get("error") or data.get("error")
        code = data.get("code")
        if isinstance(error, dict):
            code = error.get("code") or code or error.get("type")
        details = response.get("incomplete_details") or data.get("incomplete_details")
        self.code = _safe_label(code, _KNOWN_CODES)
        self.reason = _safe_label(details.get("reason") if isinstance(details, dict) else None, _INCOMPLETE_REASONS)
        # Keep the classification only. Provider messages can contain input text.
        message = (error.get("message") if isinstance(error, dict) else None) or data.get("message")
        self.blocked = self.reason == "content_filter" or self.code in {"content_policy_violation", "content_filter"} or (
            isinstance(message, str) and message.strip().casefold().rstrip(".") == "request blocked"
        )
        super().__init__(self._message())

    @property
    def transient(self) -> bool:
        if self.blocked:
            return False
        return (
            self.status in {500, 502, 503, 504}
            or self.event == "connect_error"
            or (self.event in {"response.failed", "error"} and self.code in _TRANSIENT_CODES)
        )

    def _message(self) -> str:
        if self.status == 401:
            return "ChatGPT 授权已失效，请在本机重新登录。"
        if self.code in _QUOTA_CODES:
            return "ChatGPT 订阅额度暂不可用，请检查用量和重置时间。"
        if self.code == "rate_limit_exceeded":
            return "ChatGPT 请求过于频繁，请稍后再试。"
        if self.status == 429:
            return "ChatGPT 请求过于频繁或额度暂不可用，请稍后再试。"
        if self.transient:
            return "ChatGPT 服务暂时不可用，请稍后再试。"
        if self.code in _IMAGE_CODES:
            return "ChatGPT 无法读取本次图片，请换一张图片再试。"
        if self.code == "model_not_found":
            return "当前 ChatGPT 模型不可用，请检查模型配置。"
        if self.code == "context_length_exceeded":
            return "本轮上下文过长，请精简内容后再试。"
        if self.reason in {"max_output_tokens", "max_messages"}:
            return "回复达到长度限制，未能生成完整内容，请分步提问。"
        if self.reason == "content_filter" or self.code in {"content_filter", "content_policy_violation", "image_content_policy_violation"}:
            return "本次生成因内容限制停止，请调整请求。"
        if self.event == "response.incomplete":
            return "ChatGPT 本次生成未完成，请稍后再试。"
        if self.event == "response.failed":
            return "ChatGPT 本次生成失败，请稍后再试。"
        if self.status == 200:
            return "ChatGPT 处理请求时出错，请稍后再试。"
        return f"ChatGPT 请求失败（HTTP {self.status}）。"


@dataclass(frozen=True)
class ChatGPTPlan:
    model: str
    home: Path = field(default_factory=plan_home, repr=False)
    tools: tuple[dict, ...] = field(default=(), repr=False)
    reasoning_effort: str | None = None

    @property
    def effort(self) -> str | None:
        if self.reasoning_effort:
            return self.reasoning_effort
        # Keep the Bot's latency-oriented preset separate from the account default.
        return "low" if self.model == "gpt-6.3-astra" else None

    def config(self, original: ScopedConfig) -> ScopedConfig:
        # Never expose the OAuth token to general providers, tools, or settings.
        free = {
            name: 0.0
            for name in ScopedConfig.model_fields
            if name.startswith("chat_") and name.endswith("_cost_per_million")
        }
        return original.model_copy(
            update={
                **free,
                "chat_model": self.model,
                "chat_reasoning_effort": self.effort,
                "chat_base_url": RESOURCE,
                "chat_api_key": "",
                "chat_api_format": "chatgpt",
                "chat_responses_builtin_tools": [],
                "chat_multimodal": True,
                "chat_explicit_prompt_cache": False,
            }
        )

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
        """Validate structured learning results locally on the subscription route."""
        instruction = SystemMessage(content=(
            "只输出一个符合以下 JSON Schema 的 JSON 对象，不要附加解释或 Markdown。\n"
            + json.dumps(schema.model_json_schema(), ensure_ascii=False)
        ))

        async def extract(messages: Sequence[BaseMessage]) -> BaseModel:
            result = await self.ainvoke([instruction, *messages])
            return schema.model_validate_json(result.text)

        return RunnableLambda(extract)

    def bind_tools(self, tools: Sequence[Any]) -> "ChatGPTPlan":
        schemas = []
        for tool in tools:
            fn = convert_to_openai_tool(tool)["function"]
            schemas.append({"type": "function", "strict": False, **fn})
        return replace(self, tools=tuple(schemas))

    async def astream(self, messages: Sequence[BaseMessage]) -> AsyncIterator[AIMessageChunk]:
        body: dict[str, Any] = {"model": self.model, "stream": True, "store": False, "input": _inputs(messages)}
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        if self.tools:
            body["tools"] = [
                {
                    "type": "namespace",
                    "name": NAMESPACE,
                    "description": "AI Groupmate tools",
                    "tools": list(self.tools),
                }
            ]
        rejected = None
        try:
            async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
                for attempt in range(2):
                    token = await asyncio.to_thread(access_token, self.home, rejected)
                    headers = {"Authorization": "Bearer " + token}
                    diagnostic = public_diagnostics.begin_attempt()
                    if diagnostic is not None:
                        headers["X-Client-Request-Id"] = diagnostic["client_id"]
                    try:
                        async with aconnect_sse(
                            client,
                            "POST",
                            RESOURCE + "/responses",
                            json=body,
                            headers=headers,
                        ) as source:
                            status = source.response.status_code
                            if diagnostic is not None:
                                diagnostic.update(status=status, request_id=public_diagnostics.request_id(
                                    source.response.headers.get("x-request-id")))
                            if status != 200:
                                raise _RequestFailure(status, "http")
                            # The plan endpoint sometimes omits Content-Type.
                            source.response.headers.setdefault("content-type", "text/event-stream")
                            async for event in source.aiter_sse():
                                if not event.data or event.data == "[DONE]":
                                    continue
                                data = event.json()
                                kind = data["type"]
                                if kind in ("response.failed", "response.incomplete", "error"):
                                    raise _RequestFailure(status, kind, data)
                                if kind == "response.completed":
                                    if diagnostic is not None:
                                        diagnostic["event"] = kind
                                    result = _result(data["response"], {tool["name"] for tool in self.tools})
                                    break
                                # Only heartbeats escape before completion, never partial text or calls.
                                yield AIMessageChunk(content="")
                            else:
                                raise PlanError("ChatGPT 响应中断，未执行本次工具调用。")
                    except _RequestFailure as exc:
                        failure = exc
                    except (httpx.ConnectError, httpx.ConnectTimeout):
                        failure = _RequestFailure(None, "connect_error")
                    else:
                        yield result
                        return

                    # Retry just this model request, never the graph or a completed tool.
                    retry = attempt == 0 and (failure.status == 401 or failure.transient)
                    if diagnostic is not None:
                        diagnostic.update(event=failure.event, code=failure.code, reason=failure.reason,
                                          blocked=failure.blocked, retry=retry)
                    logger.warning(
                        f"[ChatGPTPlan] event={failure.event} status={failure.status} code={failure.code} "
                        f"reason={failure.reason} attempt={attempt + 1} retry={retry}"
                    )
                    if not retry:
                        raise failure
                    if failure.status == 401:
                        rejected = token
                    else:
                        await asyncio.sleep(_RETRY_DELAY)
        except PlanError:
            raise
        except Exception as error:
            raise PlanError(f"ChatGPT 请求失败（{type(error).__name__}）。") from None

    async def ainvoke(self, messages: Sequence[BaseMessage] | str) -> AIMessage:
        if isinstance(messages, str):
            from langchain_core.messages import HumanMessage

            messages = [HumanMessage(content=messages)]
        final = None
        async for chunk in self.astream(messages):
            if chunk.response_metadata:
                final = message_chunk_to_message(chunk)
        if not isinstance(final, AIMessage):
            raise PlanError("ChatGPT 响应未完成。")
        return final


def simulation_plan() -> ChatGPTPlan | None:
    """Resolve process settings and NoneBot's .env independently of group API overrides."""
    try:
        config = get_driver().config
    except ValueError:
        config = None

    def setting(key: str) -> str:
        return str(os.environ.get(key, getattr(config, key.lower(), "")) or "").strip()

    model = setting("GROUPMATE_CHATGPT_SIMULATION_MODEL")
    if not model:
        return None
    effort = setting("GROUPMATE_CHATGPT_REASONING_EFFORT").lower()
    return ChatGPTPlan(model, reasoning_effort=effort or None)


def background_plan(
    owner_id: str, *, is_private: bool, global_config: ScopedConfig | None = None,
) -> ChatGPTPlan | None:
    """An explicit scope takes priority over the global background provider."""
    if not uses_chatgpt_plan(owner_id, is_private=is_private, global_config=global_config):
        return None
    return simulation_plan()
