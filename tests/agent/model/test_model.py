from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from agent.model.base import LLMResponse, Message, ToolCall, TokenUsage
from agent.model.anthropic import AnthropicLLM


@pytest.fixture
def mock_llm_response():
    return LLMResponse(
        content="Hello, I am openCotpus!",
        tool_calls=[],
        usage=TokenUsage(input_tokens=10, output_tokens=20),
        model_id="claude-sonnet-4-6",
    )


@pytest.fixture
def mock_tool_response():
    return LLMResponse(
        content="",
        tool_calls=[ToolCall(id="tc_1", name="shell", input={"command": "echo hi"})],
        usage=TokenUsage(input_tokens=15, output_tokens=5),
        model_id="claude-sonnet-4-6",
    )


def test_llm_response_has_tool_calls(mock_llm_response, mock_tool_response):
    assert not mock_llm_response.has_tool_calls
    assert mock_tool_response.has_tool_calls


def test_token_usage_total():
    usage = TokenUsage(input_tokens=100, output_tokens=50)
    assert usage.total == 150


@pytest.mark.asyncio
async def test_anthropic_chat_returns_response(mock_llm_response):
    llm = AnthropicLLM(model_id="claude-sonnet-4-6", api_key="test-key")

    with patch.object(llm._client.messages, "create", new=AsyncMock(return_value=_make_anthropic_response("Hello!"))):
        messages = [Message(role="user", content="Hi")]
        result = await llm.chat(messages)
        assert result.content == "Hello!"
        assert result.usage.total > 0


def _make_anthropic_response(text: str):
    """Build a minimal mock of an Anthropic API response."""
    block = MagicMock()
    block.type = "text"
    block.text = text

    resp = MagicMock()
    resp.content = [block]
    resp.usage.input_tokens = 10
    resp.usage.output_tokens = 5
    resp.model = "claude-sonnet-4-6"
    resp.model_dump.return_value = {}
    return resp
