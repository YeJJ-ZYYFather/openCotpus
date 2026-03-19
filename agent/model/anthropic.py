from __future__ import annotations

from typing import Any, AsyncIterator

import anthropic

from agent.common.config import settings
from agent.common.exceptions import ModelError
from agent.model.base import BaseLLM, LLMResponse, Message, ToolCall, TokenUsage
from agent.observability import trace_model, tracer
from agent.observability.span import SpanKind


class AnthropicLLM(BaseLLM):
    """Anthropic Claude adapter."""

    def __init__(self, model_id: str | None = None, api_key: str | None = None, base_url: str | None = None) -> None:
        super().__init__(model_id or settings.default_model_id)
        kwargs: dict[str, Any] = {
            "api_key": api_key or settings.anthropic_api_key or None,
        }
        url = base_url or settings.anthropic_base_url
        if url:
            kwargs["base_url"] = url
        self._client = anthropic.AsyncAnthropic(**kwargs)

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        input_data = {
            "model": self.model_id,
            "message_count": len(messages),
            "has_tools": bool(tools),
            "max_tokens": max_tokens,
        }
        with tracer.span("model.chat", SpanKind.MODEL, input_data=input_data) as span:
            span.metadata["model_id"] = self.model_id
            try:
                kwargs: dict[str, Any] = {
                    "model": self.model_id,
                    "max_tokens": max_tokens,
                    "messages": self._to_anthropic_messages(messages),
                }
                if system:
                    kwargs["system"] = system
                if tools:
                    kwargs["tools"] = tools

                response = await self._client.messages.create(**kwargs)
                result = self._parse_response(response)
                span.output = {
                    "content_length": len(result.content),
                    "tool_calls": len(result.tool_calls),
                    "usage": result.usage.__dict__,
                }
                span.metadata["token_usage"] = result.usage.__dict__
                return result
            except anthropic.APIError as e:
                raise ModelError(f"Anthropic API error: {e}") from e

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": max_tokens,
            "messages": self._to_anthropic_messages(messages),
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools

        async with self._client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text

    def _to_anthropic_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        result = []
        for msg in messages:
            if msg.role == "tool":
                result.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id,
                        "content": msg.content if isinstance(msg.content, str) else str(msg.content),
                    }]
                })
            elif msg.tool_calls:
                content: list[dict[str, Any]] = []
                if isinstance(msg.content, str) and msg.content:
                    content.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    content.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.input,
                    })
                result.append({"role": msg.role, "content": content})
            else:
                result.append({
                    "role": msg.role,
                    "content": msg.content,
                })
        return result

    def _parse_response(self, response: Any) -> LLMResponse:
        content = ""
        tool_calls: list[ToolCall] = []

        for block in response.content:
            if block.type == "text":
                content = block.text
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    input=block.input,
                ))

        usage = TokenUsage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            model_id=response.model,
            raw=response.model_dump(),
        )
