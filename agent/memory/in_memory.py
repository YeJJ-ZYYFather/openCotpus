from __future__ import annotations

from collections import defaultdict
from typing import Any

from agent.memory.base import BaseMemory, Message
from agent.observability import tracer
from agent.observability.span import SpanKind


class InMemoryStore(BaseMemory):
    """Simple in-process memory store. Lost on restart."""

    def __init__(self) -> None:
        self._store: dict[str, list[Message]] = defaultdict(list)

    def add(self, role: str, content: str, session_id: str = "default", metadata: dict[str, Any] | None = None) -> None:
        with tracer.span("memory.add", SpanKind.MEMORY, input_data={"role": role, "session_id": session_id}):
            self._store[session_id].append(
                Message(role=role, content=content, session_id=session_id, metadata=metadata or {})
            )

    def get_history(self, session_id: str = "default", limit: int = 50) -> list[Message]:
        with tracer.span("memory.get_history", SpanKind.MEMORY, input_data={"session_id": session_id, "limit": limit}) as span:
            msgs = self._store[session_id][-limit:]
            span.output = {"count": len(msgs)}
            return msgs

    def clear(self, session_id: str = "default") -> None:
        with tracer.span("memory.clear", SpanKind.MEMORY, input_data={"session_id": session_id}):
            self._store[session_id].clear()

    def list_sessions(self) -> list[str]:
        return list(self._store.keys())
