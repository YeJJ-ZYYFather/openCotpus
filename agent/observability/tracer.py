from __future__ import annotations

import uuid
from contextlib import contextmanager
from typing import Any, Generator

from agent.observability.span import Span, SpanKind, SpanStatus


class Tracer:
    """Manages trace/span lifecycle and dispatches to exporters."""

    def __init__(self) -> None:
        self._exporters: list[Any] = []
        self._current_trace_id: str | None = None
        self._span_stack: list[str] = []  # stack of span_ids for nesting

    def add_exporter(self, exporter: Any) -> None:
        self._exporters.append(exporter)

    def new_trace(self) -> str:
        trace_id = str(uuid.uuid4())
        self._current_trace_id = trace_id
        self._span_stack.clear()
        return trace_id

    @property
    def current_trace_id(self) -> str:
        if not self._current_trace_id:
            return self.new_trace()
        return self._current_trace_id

    @property
    def current_span_id(self) -> str | None:
        return self._span_stack[-1] if self._span_stack else None

    @contextmanager
    def span(
        self,
        name: str,
        kind: SpanKind,
        input_data: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Generator[Span, None, None]:
        s = Span(
            name=name,
            kind=kind,
            trace_id=self.current_trace_id,
            parent_id=self.current_span_id,
            input=input_data or {},
            metadata=metadata or {},
        )
        self._span_stack.append(s.span_id)
        try:
            yield s
            if s.status == SpanStatus.RUNNING:
                s.finish(SpanStatus.OK)
        except Exception as exc:
            s.error = str(exc)
            s.finish(SpanStatus.ERROR)
            raise
        finally:
            if self._span_stack and self._span_stack[-1] == s.span_id:
                self._span_stack.pop()
            self._export(s)

    def _export(self, span: Span) -> None:
        for exporter in self._exporters:
            try:
                exporter.export(span)
            except Exception:
                pass  # never let exporter failure crash the agent


# Global singleton tracer
tracer = Tracer()
