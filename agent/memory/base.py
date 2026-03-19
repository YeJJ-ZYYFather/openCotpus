from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class Message:
    role: str        # "user" | "assistant" | "tool"
    content: str
    session_id: str = "default"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "session_id": self.session_id,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class BaseMemory(ABC):
    """Abstract base class for conversation memory backends."""

    @abstractmethod
    def add(self, role: str, content: str, session_id: str = "default", metadata: dict[str, Any] | None = None) -> None: ...

    @abstractmethod
    def get_history(self, session_id: str = "default", limit: int = 50) -> list[Message]: ...

    @abstractmethod
    def clear(self, session_id: str = "default") -> None: ...

    @abstractmethod
    def list_sessions(self) -> list[str]: ...
