from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from agent.common.exceptions import ToolError
from agent.observability import tracer
from agent.observability.span import SpanKind
from agent.tools.base import BaseTool, ToolResult


class FileTool(BaseTool):
    """Read, write, delete, list files within a sandboxed root directory."""

    def __init__(self, root: Path | str | None = None) -> None:
        self._root = Path(root).resolve() if root else Path.cwd()

    @property
    def name(self) -> str:
        return "file"

    @property
    def description(self) -> str:
        return (
            "Perform file operations: read, write, delete, list. "
            "All paths are relative to the working directory. "
            "Cannot access files outside the sandboxed root."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "write", "delete", "list"],
                    "description": "Operation to perform",
                },
                "path": {
                    "type": "string",
                    "description": "File or directory path (relative to root)",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write (required for 'write')",
                },
            },
            "required": ["action", "path"],
        }

    async def execute(self, input: dict[str, Any]) -> ToolResult:
        action: str = input.get("action", "")
        raw_path: str = input.get("path", "")

        with tracer.span(f"tool.file.{action}", SpanKind.TOOL, input_data={"action": action, "path": raw_path}) as span:
            try:
                target = self._safe_path(raw_path)
            except ToolError as e:
                span.error = str(e)
                return ToolResult(content=str(e), is_error=True)

            try:
                if action == "read":
                    return self._read(target, span)
                elif action == "write":
                    return self._write(target, input.get("content", ""), span)
                elif action == "delete":
                    return self._delete(target, span)
                elif action == "list":
                    return self._list(target, span)
                else:
                    msg = f"Unknown action: {action}"
                    span.error = msg
                    return ToolResult(content=msg, is_error=True)
            except Exception as e:
                span.error = str(e)
                raise ToolError("file", str(e)) from e

    def _safe_path(self, raw: str) -> Path:
        target = (self._root / raw).resolve()
        if not str(target).startswith(str(self._root)):
            raise ToolError("file", f"Path '{raw}' escapes sandbox root.")
        return target

    def _read(self, path: Path, span: Any) -> ToolResult:
        if not path.exists():
            return ToolResult(content=f"File not found: {path}", is_error=True)
        if not path.is_file():
            return ToolResult(content=f"Not a file: {path}", is_error=True)
        content = path.read_text(encoding="utf-8", errors="replace")
        span.output = {"size_bytes": path.stat().st_size}
        return ToolResult(content=content)

    def _write(self, path: Path, content: str, span: Any) -> ToolResult:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        span.output = {"size_bytes": len(content.encode())}
        return ToolResult(content=f"Written {len(content)} chars to {path.name}")

    def _delete(self, path: Path, span: Any) -> ToolResult:
        if not path.exists():
            return ToolResult(content=f"File not found: {path}", is_error=True)
        path.unlink()
        span.output = {"deleted": str(path)}
        return ToolResult(content=f"Deleted: {path.name}")

    def _list(self, path: Path, span: Any) -> ToolResult:
        target = path if path.is_dir() else path.parent
        if not target.exists():
            return ToolResult(content=f"Directory not found: {target}", is_error=True)
        entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name))
        lines = [f"{'[D]' if e.is_dir() else '[F]'} {e.name}" for e in entries]
        span.output = {"entry_count": len(lines)}
        return ToolResult(content="\n".join(lines) if lines else "(empty)")
