from __future__ import annotations

import json

from rich.console import Console
from rich.text import Text

from agent.observability.exporters.base import BaseExporter
from agent.observability.span import Span, SpanKind, SpanStatus

_console = Console(stderr=True)

_KIND_COLOR = {
    SpanKind.MODEL: "cyan",
    SpanKind.TOOL: "yellow",
    SpanKind.MEMORY: "magenta",
    SpanKind.SKILL: "blue",
    SpanKind.AGENT: "green",
    SpanKind.GATEWAY: "white",
}

_STATUS_COLOR = {
    SpanStatus.OK: "green",
    SpanStatus.ERROR: "red",
    SpanStatus.RUNNING: "yellow",
}

_LEVEL_ORDER = ["DEBUG", "INFO", "WARNING", "ERROR"]


class ConsoleExporter(BaseExporter):
    def __init__(self, level: str = "INFO") -> None:
        self._level = level

    def export(self, span: Span) -> None:
        if not self._should_show(span):
            return

        kind_color = _KIND_COLOR.get(span.kind, "white")
        status_color = _STATUS_COLOR.get(span.status, "white")
        duration = f"{span.duration_ms:.1f}ms" if span.duration_ms is not None else "-"

        line = Text()
        line.append(f"[{span.kind.value:<8}]", style=f"bold {kind_color}")
        line.append(f" [{span.status.value}]", style=f"bold {status_color}")
        line.append(f" {span.name}", style="bold")
        line.append(f"  ({duration})", style="dim")

        if span.error:
            line.append(f"\n  ERROR: {span.error}", style="red")

        _console.print(line)

    def _should_show(self, span: Span) -> bool:
        # Always show errors
        if span.status == SpanStatus.ERROR:
            return True
        return _LEVEL_ORDER.index(self._level) <= _LEVEL_ORDER.index("INFO")
