from agent.model.base import BaseLLM, LLMResponse, Message, ToolCall, TokenUsage
from agent.model.anthropic import AnthropicLLM
from agent.model.openai import OpenAILLM


def create_llm(provider: str | None = None, model_id: str | None = None) -> BaseLLM:
    from agent.common.config import settings
    p = provider or settings.default_model_provider
    if p == "anthropic":
        return AnthropicLLM(model_id=model_id)
    if p == "openai":
        return OpenAILLM(model_id=model_id)
    raise ValueError(f"Unknown provider: {p}")


__all__ = [
    "BaseLLM", "LLMResponse", "Message", "ToolCall", "TokenUsage",
    "AnthropicLLM", "OpenAILLM", "create_llm",
]
