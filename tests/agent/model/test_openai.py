"""Tests for OpenAI model adapter."""
from __future__ import annotations

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agent.model.base import LLMResponse, Message, ToolCall, TokenUsage
from agent.model.openai import OpenAILLM


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_openai_response(text: str, tool_calls: list | None = None):
    """Build a minimal mock of an OpenAI chat completion response."""
    message = MagicMock()
    message.content = text
    message.tool_calls = tool_calls

    choice = MagicMock()
    choice.message = message

    usage = MagicMock()
    usage.prompt_tokens = 10
    usage.completion_tokens = 5

    resp = MagicMock()
    resp.choices = [choice]
    resp.usage = usage
    resp.model = "gpt-4o"
    resp.model_dump.return_value = {}
    return resp


def _make_openai_tool_call(tc_id: str, name: str, arguments: dict):
    tc = MagicMock()
    tc.id = tc_id
    tc.type = "function"
    tc.function = MagicMock()
    tc.function.name = name
    tc.function.arguments = json.dumps(arguments)
    return tc


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestOpenAILLM:
    def test_init_with_defaults(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")
        assert llm.model_id == "gpt-4o"

    def test_init_with_custom_base_url(self):
        llm = OpenAILLM(
            model_id="deepseek-chat",
            api_key="test-key",
            base_url="https://api.deepseek.com/v1",
        )
        assert llm.model_id == "deepseek-chat"
        assert llm._client.base_url.host == "api.deepseek.com"

    @pytest.mark.asyncio
    async def test_chat_returns_text_response(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")

        mock_resp = _make_openai_response("Hello from OpenAI!")
        with patch.object(
            llm._client.chat.completions,
            "create",
            new=AsyncMock(return_value=mock_resp),
        ):
            messages = [Message(role="user", content="Hi")]
            result = await llm.chat(messages)

            assert isinstance(result, LLMResponse)
            assert result.content == "Hello from OpenAI!"
            assert result.has_tool_calls is False
            assert result.usage.input_tokens == 10
            assert result.usage.output_tokens == 5

    @pytest.mark.asyncio
    async def test_chat_with_tool_calls(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")

        tc = _make_openai_tool_call("call_123", "shell", {"command": "ls"})
        mock_resp = _make_openai_response("", tool_calls=[tc])
        with patch.object(
            llm._client.chat.completions,
            "create",
            new=AsyncMock(return_value=mock_resp),
        ):
            messages = [Message(role="user", content="List files")]
            result = await llm.chat(messages)

            assert result.has_tool_calls is True
            assert len(result.tool_calls) == 1
            assert result.tool_calls[0].name == "shell"
            assert result.tool_calls[0].input == {"command": "ls"}
            assert result.tool_calls[0].id == "call_123"

    @pytest.mark.asyncio
    async def test_chat_with_system_prompt(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")

        mock_resp = _make_openai_response("I am a helpful assistant")
        with patch.object(
            llm._client.chat.completions,
            "create",
            new=AsyncMock(return_value=mock_resp),
        ) as mock_create:
            messages = [Message(role="user", content="Who are you?")]
            await llm.chat(messages, system="You are helpful")

            call_kwargs = mock_create.call_args[1]
            assert call_kwargs["messages"][0]["role"] == "system"
            assert call_kwargs["messages"][0]["content"] == "You are helpful"

    @pytest.mark.asyncio
    async def test_chat_passes_tools_in_openai_format(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")

        mock_resp = _make_openai_response("ok")
        with patch.object(
            llm._client.chat.completions,
            "create",
            new=AsyncMock(return_value=mock_resp),
        ) as mock_create:
            tools = [{
                "name": "shell",
                "description": "Run a shell command",
                "input_schema": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            }]
            messages = [Message(role="user", content="Hi")]
            await llm.chat(messages, tools=tools)

            call_kwargs = mock_create.call_args[1]
            oai_tools = call_kwargs["tools"]
            assert len(oai_tools) == 1
            assert oai_tools[0]["type"] == "function"
            assert oai_tools[0]["function"]["name"] == "shell"
            assert "parameters" in oai_tools[0]["function"]


class TestOpenAIMessageConversion:
    def test_user_message(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")
        messages = [Message(role="user", content="Hello")]
        result = llm._to_openai_messages(messages)
        assert result == [{"role": "user", "content": "Hello"}]

    def test_system_prepended(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")
        messages = [Message(role="user", content="Hi")]
        result = llm._to_openai_messages(messages, system="Be helpful")
        assert result[0] == {"role": "system", "content": "Be helpful"}
        assert result[1] == {"role": "user", "content": "Hi"}

    def test_tool_result_message(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")
        messages = [Message(role="tool", content="file list", tool_call_id="call_1")]
        result = llm._to_openai_messages(messages)
        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "call_1"
        assert result[0]["content"] == "file list"

    def test_assistant_with_tool_calls(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")
        tc = ToolCall(id="call_1", name="shell", input={"command": "ls"})
        messages = [Message(role="assistant", content="Let me check", tool_calls=[tc])]
        result = llm._to_openai_messages(messages)
        assert result[0]["role"] == "assistant"
        assert len(result[0]["tool_calls"]) == 1
        assert result[0]["tool_calls"][0]["function"]["name"] == "shell"


class TestOpenAIToolConversion:
    def test_converts_anthropic_to_openai_format(self):
        llm = OpenAILLM(model_id="gpt-4o", api_key="test-key")
        tools = [{
            "name": "shell",
            "description": "Execute shell command",
            "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
            },
        }]
        result = llm._to_openai_tools(tools)
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "shell"
        assert result[0]["function"]["parameters"]["type"] == "object"


class TestCreateLLMFactory:
    def test_create_openai(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test"}):
            from agent.model import create_llm
            llm = create_llm(provider="openai", model_id="gpt-4o")
            assert isinstance(llm, OpenAILLM)

    def test_create_anthropic(self):
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test"}):
            from agent.model import create_llm
            from agent.model.anthropic import AnthropicLLM
            llm = create_llm(provider="anthropic", model_id="claude-sonnet-4-6")
            assert isinstance(llm, AnthropicLLM)

    def test_unknown_provider_raises(self):
        from agent.model import create_llm
        with pytest.raises(ValueError, match="Unknown provider"):
            create_llm(provider="unknown")


# ---------------------------------------------------------------------------
# Integration test — real API call (requires .env configured)
# ---------------------------------------------------------------------------


class TestOpenAIIntegration:
    """Real API call tests. Skipped if OPENAI_API_KEY is not set."""

    @pytest.fixture(autouse=True)
    def _require_api_key(self):
        from agent.common.config import settings
        if not settings.openai_api_key:
            pytest.skip("OPENAI_API_KEY not configured")

    @pytest.mark.asyncio
    async def test_real_chat(self):
        """Send a simple message to the configured OpenAI-compatible API and verify response."""
        from agent.common.config import settings

        llm = OpenAILLM(
            model_id=settings.default_model_id if settings.default_model_provider == "openai" else "deepseek-chat",
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url or None,
        )

        messages = [Message(role="user", content="请用一句话介绍你自己")]
        result = await llm.chat(messages, max_tokens=100)

        assert isinstance(result, LLMResponse)
        assert len(result.content) > 0
        assert result.usage.total > 0
        print(f"\n[Integration] model={result.model_id}, "
              f"tokens={result.usage.total}, "
              f"response={result.content[:100]}")
