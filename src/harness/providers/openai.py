"""OpenAI (and OpenAI-compatible) adapter using the official openai SDK."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

from harness.core.models import (
    Message,
    ModelConfig,
    ModelResponse,
    Role,
    StreamChunk,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from harness.providers.base import ProviderRegistry
from harness.providers.pricing import estimate_cost_usd


def to_openai_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert canonical Harness messages into OpenAI Chat Completions dicts."""
    result: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == Role.TOOL:
            result.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "",
                    "content": msg.content,
                }
            )
            continue

        entry: dict[str, Any] = {"role": str(msg.role), "content": msg.content}
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in msg.tool_calls
            ]
        result.append(entry)
    return result


def to_openai_tools(tools: list[ToolSpec] | None) -> list[dict[str, Any]] | None:
    """Convert canonical ToolSpecs into OpenAI function tool definitions."""
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters_schema,
            },
        }
        for t in tools
    ]


def parse_openai_tool_calls(raw_calls: Any) -> list[ToolCall]:
    """Parse OpenAI tool_calls objects into canonical ToolCall models."""
    if not raw_calls:
        return []
    parsed: list[ToolCall] = []
    for tc in raw_calls:
        fn = getattr(tc, "function", None)
        if fn is None and isinstance(tc, dict):
            fn = tc.get("function", {})
            tc_id = tc.get("id") or uuid.uuid4().hex[:12]
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
        else:
            tc_id = getattr(tc, "id", None) or uuid.uuid4().hex[:12]
            name = getattr(fn, "name", "")
            raw_args = getattr(fn, "arguments", "{}")

        try:
            arguments = (
                json.loads(raw_args)
                if isinstance(raw_args, str)
                else dict(raw_args or {})
            )
        except json.JSONDecodeError:
            arguments = {"_raw": raw_args}

        parsed.append(ToolCall(id=tc_id, name=name, arguments=arguments))
    return parsed


def extract_openai_usage(resp: Any, model_name: str) -> TokenUsage:
    """Extract token usage and estimated USD cost from an OpenAI-style response."""
    usage = getattr(resp, "usage", None)
    if not usage:
        return TokenUsage()
    input_tokens = getattr(usage, "prompt_tokens", 0) or 0
    output_tokens = getattr(usage, "completion_tokens", 0) or 0
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=estimate_cost_usd(model_name, input_tokens, output_tokens),
    )


_ADAPTER_OPTION_KEYS = frozenset({"base_url", "api_key"})


def build_openai_kwargs(
    messages: list[Message],
    tools: list[ToolSpec] | None,
    config: ModelConfig | None,
    default_model: str,
) -> tuple[str, dict[str, Any]]:
    """Build keyword arguments for OpenAI / LiteLLM chat completion calls."""
    cfg = config or ModelConfig(provider="openai", model=default_model)
    model_name = cfg.model or default_model
    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": to_openai_messages(messages),
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    openai_tools = to_openai_tools(tools)
    if openai_tools:
        kwargs["tools"] = openai_tools
    elif cfg.response_schema is not None:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "harness_response",
                "schema": cfg.response_schema,
            },
        }
    if cfg.provider_options:
        api_options = {
            k: v
            for k, v in cfg.provider_options.items()
            if k not in _ADAPTER_OPTION_KEYS
        }
        kwargs.update(api_options)
    return model_name, kwargs


class OpenAIAdapter:
    """Adapter translating canonical Harness models to/from OpenAI Chat Completions."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str = "gpt-4o-mini",
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package is required for OpenAIAdapter. "
                "Install with: pip install 'harness-ai[openai]'"
            ) from exc

        key = api_key or os.environ.get("OPENAI_API_KEY")
        resolved_base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        if not key and not resolved_base_url:
            raise ValueError("OPENAI_API_KEY is not set.")

        self._client = AsyncOpenAI(
            api_key=key or "local-key",
            base_url=resolved_base_url,
        )
        self._default_model = default_model

    async def generate(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        config: ModelConfig | None = None,
    ) -> ModelResponse:
        model_name, kwargs = build_openai_kwargs(
            messages, tools, config, self._default_model
        )
        resp = await self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message
        return ModelResponse(
            content=choice.content or "",
            tool_calls=parse_openai_tool_calls(getattr(choice, "tool_calls", None)),
            usage=extract_openai_usage(resp, model_name),
        )

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        config: ModelConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        model_name, kwargs = build_openai_kwargs(
            messages, tools, config, self._default_model
        )
        kwargs["stream"] = True
        kwargs.setdefault("stream_options", {"include_usage": True})
        stream_resp = await self._client.chat.completions.create(**kwargs)
        async for item in consume_openai_stream(stream_resp, model_name):
            yield item


async def consume_openai_stream(
    stream_resp: Any, model_name: str
) -> AsyncIterator[StreamChunk]:
    """Consume an OpenAI-compatible async stream and yield normalized StreamChunks."""
    text_parts: list[str] = []
    tc_acc: dict[int, dict[str, str]] = {}
    usage = TokenUsage()

    async for chunk in stream_resp:
        if getattr(chunk, "usage", None):
            usage = extract_openai_usage(chunk, model_name)
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        if delta is None:
            continue
        content = getattr(delta, "content", None) or ""
        if content:
            text_parts.append(content)
            yield StreamChunk(delta=content)

        for tc_delta in getattr(delta, "tool_calls", None) or []:
            idx = getattr(tc_delta, "index", 0)
            entry = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            if getattr(tc_delta, "id", None):
                entry["id"] = tc_delta.id
            fn = getattr(tc_delta, "function", None)
            if fn is not None:
                if getattr(fn, "name", None):
                    entry["name"] += fn.name
                if getattr(fn, "arguments", None):
                    entry["arguments"] += fn.arguments

    tool_calls = [
        ToolCall(
            id=item["id"] or uuid.uuid4().hex[:12],
            name=item["name"],
            arguments=_safe_json_loads(item["arguments"]),
        )
        for _, item in sorted(tc_acc.items())
        if item["name"]
    ]
    yield StreamChunk(
        response=ModelResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            usage=usage,
        )
    )


def _safe_json_loads(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else {"value": loaded}
    except json.JSONDecodeError:
        return {"_raw": raw}


ProviderRegistry.register(
    "openai",
    lambda cfg: OpenAIAdapter(
        api_key=cfg.provider_options.get("api_key"),
        base_url=cfg.provider_options.get("base_url"),
        default_model=cfg.model,
    ),
)
