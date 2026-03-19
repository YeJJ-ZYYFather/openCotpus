from __future__ import annotations

import json
from pathlib import Path

from agent.observability.exporters.base import BaseExporter
from agent.observability.span import Span


class JsonlExporter(BaseExporter):
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, span: Span) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(span.to_dict(), ensure_ascii=False) + "\n")
