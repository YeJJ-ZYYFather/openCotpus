from __future__ import annotations

from abc import ABC, abstractmethod

from agent.observability.span import Span


class BaseExporter(ABC):
    @abstractmethod
    def export(self, span: Span) -> None: ...

    def close(self) -> None:
        pass
