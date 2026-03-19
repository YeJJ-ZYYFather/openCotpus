from __future__ import annotations

import uuid
from typing import Any, AsyncIterator

from agent.common.config import settings
from agent.common.exceptions import ModelError
from agent.common.logger import logger
from agent.memory.base import BaseMemory
from agent.model.base import BaseLLM, Message as LLMMessage
from agent.observability import tracer
from agent.observability.span import SpanKind
from agent.tools.registry import ToolRegistry

_DEFAULT_SYSTEM = (
    "You are openCotpus, a helpful AI assistant. "
    "You have access to tools to help you complete tasks. "
    "Think step by step and use tools when needed."
)

_MAX_ITERATIONS = 10  # Safety limit for tool-use loops


class Agent:
    """
    Core ReAct agent: Reason -> Act (tool call) -> Observe -> repeat until done.
    """

    def __init__(
        self,
        llm: BaseLLM,
        memory: BaseMemory,
        tool_registry: ToolRegistry,
        system_prompt: str = _DEFAULT_SYSTEM,
        session_id: str | None = None,
    ) -> None:
        self.llm = llm
        self.memory = memory
        self.tool_registry = tool_registry
        self.system_prompt = system_prompt
        self.session_id = session_id or str(uuid.uuid4())

    async def chat(self, user_input: str) -> str:
        """Process a user message and return the final response (non-streaming)."""
        trace_id = tracer.new_trace()
        logger.info(f"[Agent] New turn | trace={trace_id} session={self.session_id}")

        with tracer.span("agent.turn", SpanKind.AGENT, input_data={"user_input": user_input[:200]}) as root_span:
            # Persist user message
            self.memory.add("user", user_input, session_id=self.session_id)

            # Build LLM messages from history
            history = self.memory.get_history(session_id=self.session_id)
            messages = [LLMMessage(role=m.role, content=m.content) for m in history]

            tools = self.tool_registry.to_llm_schemas()
            final_response = ""

            for iteration in range(_MAX_ITERATIONS):
                response = await self.llm.chat(
                    messages=messages,
                    tools=tools or None,
                    system=self.system_prompt,
                )

                if not response.has_tool_calls:
                    # Final answer
                    final_response = response.content
                    break

                # Append assistant message with tool calls
                messages.append(LLMMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                ))

                # Execute each tool call and collect results
                for tool_call in response.tool_calls:
                    logger.info(f"[Agent] Tool call: {tool_call.name} | input={tool_call.input}")
                    result = await self.tool_registry.execute(tool_call.name, tool_call.input)

                    tool_content = result.to_llm_content()
                    messages.append(LLMMessage(
                        role="tool",
                        content=tool_content,
                        tool_call_id=tool_call.id,
                    ))

                if iteration == _MAX_ITERATIONS - 1:
                    final_response = "[Max iterations reached. Partial result returned.]"
                    root_span.error = "max_iterations"

            # Persist assistant response
            self.memory.add("assistant", final_response, session_id=self.session_id)
            root_span.output = {"response_length": len(final_response), "iterations": iteration + 1}

        return final_response

    async def stream_chat(self, user_input: str) -> AsyncIterator[str]:
        """Stream the final response (no tool use in streaming mode for simplicity)."""
        self.memory.add("user", user_input, session_id=self.session_id)
        history = self.memory.get_history(session_id=self.session_id)
        messages = [LLMMessage(role=m.role, content=m.content) for m in history]

        full_response = ""
        async for chunk in self.llm.stream(messages=messages, system=self.system_prompt):
            full_response += chunk
            yield chunk

        self.memory.add("assistant", full_response, session_id=self.session_id)
