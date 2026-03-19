from __future__ import annotations

from agent.common.config import settings
from agent.observability.tracer import tracer
from agent.observability.span import Span, SpanKind, SpanStatus
from agent.observability.decorators import trace_model, trace_tool, trace_memory, trace_skill, trace_agent


def setup_observability() -> None:
    """Initialize and register exporters based on settings."""
    from agent.observability.exporters.console import ConsoleExporter
    from agent.observability.exporters.jsonl import JsonlExporter
    from agent.observability.exporters.sqlite import SQLiteExporter

    for name in settings.observability_exporter_list:
        if name == "console":
            tracer.add_exporter(ConsoleExporter(level=settings.observability_console_level))
        elif name == "jsonl":
            tracer.add_exporter(JsonlExporter(path=settings.observability_log_path))
        elif name == "sqlite":
            tracer.add_exporter(SQLiteExporter(path=settings.observability_db_path))


__all__ = [
    "tracer",
    "setup_observability",
    "Span",
    "SpanKind",
    "SpanStatus",
    "trace_model",
    "trace_tool",
    "trace_memory",
    "trace_skill",
    "trace_agent",
]
