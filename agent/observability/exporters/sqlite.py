from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from agent.observability.exporters.base import BaseExporter
from agent.observability.span import Span

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS spans (
    span_id     TEXT PRIMARY KEY,
    trace_id    TEXT NOT NULL,
    parent_id   TEXT,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL,
    start_time  TEXT NOT NULL,
    end_time    TEXT,
    duration_ms REAL,
    input       TEXT,
    output      TEXT,
    metadata    TEXT,
    error       TEXT
);
CREATE INDEX IF NOT EXISTS idx_spans_trace_id ON spans(trace_id);
CREATE INDEX IF NOT EXISTS idx_spans_kind     ON spans(kind);
CREATE INDEX IF NOT EXISTS idx_spans_status   ON spans(status);
"""


class SQLiteExporter(BaseExporter):
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.executescript(_CREATE_TABLE)
        self._conn.commit()

    def export(self, span: Span) -> None:
        d = span.to_dict()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO spans
            (span_id, trace_id, parent_id, name, kind, status,
             start_time, end_time, duration_ms, input, output, metadata, error)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                d["span_id"], d["trace_id"], d["parent_id"],
                d["name"], d["kind"], d["status"],
                d["start_time"], d["end_time"], d["duration_ms"],
                json.dumps(d["input"], ensure_ascii=False),
                json.dumps(d["output"], ensure_ascii=False),
                json.dumps(d["metadata"], ensure_ascii=False),
                d["error"],
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
