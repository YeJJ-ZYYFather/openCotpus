"""OpenAI-compatible model adapter.

Supports official OpenAI API and any OpenAI-compatible endpoint
(e.g. vLLM, Ollama, DeepSeek, Moonshot, etc.) via configurable base_url.
"""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import openai

from agent.common.config import settings
from agent.common.exceptions import ModelError
from agent.model.base import BaseLLM, LLMResponse, Message, ToolCall, TokenUsage
from agent.observability import tracer
from agent.observability.span import SpanKind


class OpenAILLM(BaseLLM):
    """OpenAI-compatible adapter (GPT, DeepSeek, Moonshot, vLLM, etc.)."""

    def __init__(
        self,
        model_id: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        super().__init__(model_id or settings.default_model_id)
        self._client = openai.AsyncOpenAI(
            api_key=api_key or settings.openai_api_key or None,
            base_url=base_url or settings.openai_base_url or None,
        )

    # ------------------------------------------------------------------
    # chat (non-streaming)
    # ------------------------------------------------------------------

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
                    "messages": self._to_openai_messages(messages, system),
                }
                if tools:
                    kwargs["tools"] = self._to_openai_tools(tools)

                response = await self._client.chat.completions.create(**kwargs)
                result = self._parse_response(response)

                span.output = {
                    "content_length": len(result.content),
                    "tool_calls": len(result.tool_calls),
                    "usage": result.usage.__dict__,
                }
                span.metadata["token_usage"] = result.usage.__dict__
                return result

            except openai.APIError as e:
                raise ModelError(f"OpenAI API error: {e}") from e

    # ------------------------------------------------------------------
    # stream
    # ------------------------------------------------------------------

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
            "messages": self._to_openai_messages(messages, system),
            "stream": True,
        }
        if tools:
            kwargs["tools"] = self._to_openai_tools(tools)

        stream = await self._client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    # ------------------------------------------------------------------
    # Message conversion: internal → OpenAI format
    # ------------------------------------------------------------------

    def _to_openai_messages(
        self, messages: list[Message], system: str | None = None
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []

        # System prompt as first message
        if system:
            result.append({"role": "system", "content": system})

        for msg in messages:
            if msg.role == "tool":
                # Tool result message
                result.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "",
                    "content": msg.content if isinstance(msg.content, str) else json.dumps(msg.content),
                })
            elif msg.role == "assistant" and msg.tool_calls:
                # Assistant message with tool calls
                oai_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content if isinstance(msg.content, str) else None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.input),
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
                result.append(oai_msg)
            else:
                result.append({
                    "role": msg.role,
                    "content": msg.content,
                })

        return result

    # ------------------------------------------------------------------
    # Tool schema conversion: Anthropic-style → OpenAI function calling
    # ------------------------------------------------------------------

    def _to_openai_tools(
        self, tools: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Convert Anthropic-style tool schemas to OpenAI function-calling format.

        Anthropic format:
            {"name": "...", "description": "...", "input_schema": {...}}
        OpenAI format:
            {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
        """
        oai_tools: list[dict[str, Any]] = []
        for tool in tools:
            oai_tools.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", tool.get("parameters", {})),
                },
            })
        return oai_tools

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(self, response: Any) -> LLMResponse:
        choice = response.choices[0]
        message = choice.message

        content = message.content or ""
        tool_calls: list[ToolCall] = []

        if message.tool_calls:
            for tc in message.tool_calls:
                try:
                    arguments = json.loads(tc.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    arguments = {"raw": tc.function.arguments}

                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    input=arguments,
                ))

        usage = TokenUsage()
        if response.usage:
            usage = TokenUsage(
                input_tokens=response.usage.prompt_tokens or 0,
                output_tokens=response.usage.completion_tokens or 0,
            )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            model_id=response.model or self.model_id,
            raw=response.model_dump(),
        )
