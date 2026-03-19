from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.memory.base import BaseMemory, Message
from agent.observability import tracer
from agent.observability.span import SpanKind

_CREATE = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL,
    role        TEXT    NOT NULL,
    content     TEXT    NOT NULL,
    timestamp   TEXT    NOT NULL,
    metadata    TEXT    NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
"""


class SQLiteMemory(BaseMemory):
    """Persistent conversation memory backed by SQLite."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        from agent.common.config import settings
        self._path = Path(db_path or settings.memory_db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.executescript(_CREATE)
        self._conn.commit()

    def add(self, role: str, content: str, session_id: str = "default", metadata: dict[str, Any] | None = None) -> None:
        with tracer.span("memory.add", SpanKind.MEMORY, input_data={"role": role, "session_id": session_id}):
            self._conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, metadata) VALUES (?,?,?,?,?)",
                (session_id, role, content, datetime.now(timezone.utc).isoformat(), json.dumps(metadata or {}))
            )
            self._conn.commit()

    def get_history(self, session_id: str = "default", limit: int = 50) -> list[Message]:
        with tracer.span("memory.get_history", SpanKind.MEMORY, input_data={"session_id": session_id, "limit": limit}) as span:
            rows = self._conn.execute(
                "SELECT role, content, timestamp, metadata FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, limit)
            ).fetchall()
            msgs = [
                Message(
                    role=r[0],
                    content=r[1],
                    session_id=session_id,
                    timestamp=datetime.fromisoformat(r[2]),
                    metadata=json.loads(r[3]),
                )
                for r in reversed(rows)
            ]
            span.output = {"count": len(msgs)}
            return msgs

    def clear(self, session_id: str = "default") -> None:
        with tracer.span("memory.clear", SpanKind.MEMORY, input_data={"session_id": session_id}):
            self._conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
            self._conn.commit()

    def list_sessions(self) -> list[str]:
        rows = self._conn.execute("SELECT DISTINCT session_id FROM messages").fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        self._conn.close()
