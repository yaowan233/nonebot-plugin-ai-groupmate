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
from httpx_sse import aconnect_sse
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ToolMessage,
    SystemMessage,
    AIMessageChunk,
    message_chunk_to_message,
)
from langchain_core.utils.function_calling import convert_to_openai_tool

from ..config import ScopedConfig
from ..chatgpt_auth import RESOURCE, PlanError, plan_home, access_token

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


def _failure(status: int, code: str = "") -> PlanError:
    if status == 401:
        return PlanError("ChatGPT 授权已失效，请在本机重新登录。")
    if status == 429 or code in {
        "subscription_sharing_usage_limit_exceeded",
        "subscription_sharing_usage_unavailable",
    }:
        return PlanError("ChatGPT 订阅额度暂不可用，请检查用量和重置时间。")
    return PlanError(f"ChatGPT 请求未完成（HTTP {status}），请检查模型和授权。")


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
                "chat_api_format": "openai",
                "chat_responses_builtin_tools": [],
                "chat_multimodal": True,
                "chat_explicit_prompt_cache": False,
            }
        )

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
        token = None
        try:
            async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
                for attempt in range(2):
                    token = await asyncio.to_thread(access_token, self.home, token)
                    async with aconnect_sse(
                        client,
                        "POST",
                        RESOURCE + "/responses",
                        json=body,
                        headers={"Authorization": "Bearer " + token},
                    ) as source:
                        status = source.response.status_code
                        if status == 401 and attempt == 0:
                            continue
                        if status != 200:
                            raise _failure(status)
                        # The plan endpoint sometimes returns SSE without Content-Type.
                        # Reject conflicting media types and still require response.completed.
                        source.response.headers.setdefault("content-type", "text/event-stream")
                        async for event in source.aiter_sse():
                            if not event.data or event.data == "[DONE]":
                                continue
                            data = event.json()
                            kind = data["type"]
                            if kind in ("response.failed", "response.incomplete", "error"):
                                error = (data.get("response") or {}).get("error") or data.get("error") or data
                                raise _failure(status, error.get("code", ""))
                            if kind == "response.completed":
                                yield _result(data["response"], {tool["name"] for tool in self.tools})
                                return
                            # Keep the graph idle timer alive without executing deltas.
                            yield AIMessageChunk(content="")
                        raise PlanError("ChatGPT 响应中断，未执行本次工具调用。")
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
