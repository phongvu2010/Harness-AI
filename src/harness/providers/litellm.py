"""LiteLLM adapter supporting 100+ providers via a single unified interface."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from harness.core.models import (
    Message,
    ModelConfig,
    ModelResponse,
    StreamChunk,
    ToolSpec,
)
from harness.providers.base import ProviderRegistry
from harness.providers.openai import (
    build_openai_kwargs,
    consume_openai_stream,
    extract_openai_usage,
    parse_openai_tool_calls,
)


class LiteLLMAdapter:
    """Adapter delegating generate() and stream() to litellm.acompletion."""

    def __init__(self, default_model: str = "gpt-4o-mini") -> None:
        try:
            import litellm
        except ImportError as exc:
            raise ImportError(
                "litellm package is required for LiteLLMAdapter. "
                "Install with: pip install 'harness-ai[litellm]'"
            ) from exc

        self._litellm: Any = litellm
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
        resp = await self._litellm.acompletion(**kwargs)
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
        stream_resp = await self._litellm.acompletion(**kwargs)
        async for item in consume_openai_stream(stream_resp, model_name):
            yield item


ProviderRegistry.register(
    "litellm",
    lambda cfg: LiteLLMAdapter(default_model=cfg.model),
)
