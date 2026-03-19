from __future__ import annotations

import asyncio
import shlex
from typing import Any

from agent.common.exceptions import ToolError
from agent.observability import tracer
from agent.observability.span import SpanKind
from agent.tools.base import BaseTool, ToolResult

# Commands that are outright denied regardless of context
_BLACKLIST = frozenset([
    "rm", "rmdir", "del", "format", "mkfs",
    "shutdown", "reboot", "halt", "poweroff",
    "dd", ":(){ :|:& };:",  # fork bomb
])


class ShellTool(BaseTool):
    """Execute shell commands with timeout and basic safety controls."""

    def __init__(self, timeout: int = 30, allowed_commands: list[str] | None = None) -> None:
        self._timeout = timeout
        self._allowed_commands = set(allowed_commands) if allowed_commands else None

    @property
    def name(self) -> str:
        return "shell"

    @property
    def description(self) -> str:
        return (
            "Execute a shell command and return stdout/stderr. "
            "Use for running scripts, CLI tools, or system commands. "
            "Dangerous destructive commands are blocked."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default: 30)",
                },
            },
            "required": ["command"],
        }

    async def execute(self, input: dict[str, Any]) -> ToolResult:
        command: str = input.get("command", "").strip()
        timeout: int = input.get("timeout", self._timeout)

        with tracer.span("tool.shell", SpanKind.TOOL, input_data={"command": command}) as span:
            # Safety check
            try:
                tokens = shlex.split(command)
            except ValueError:
                tokens = command.split()

            if tokens:
                cmd_name = tokens[0].split("/")[-1].split("\\")[-1]
                if cmd_name in _BLACKLIST:
                    error_msg = f"Command '{cmd_name}' is blocked for safety reasons."
                    span.error = error_msg
                    return ToolResult(content=error_msg, is_error=True)

                if self._allowed_commands and cmd_name not in self._allowed_commands:
                    error_msg = f"Command '{cmd_name}' is not in the allowed list."
                    span.error = error_msg
                    return ToolResult(content=error_msg, is_error=True)

            try:
                proc = await asyncio.create_subprocess_shell(
                    command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(), timeout=timeout
                    )
                except asyncio.TimeoutError:
                    proc.kill()
                    msg = f"Command timed out after {timeout}s"
                    span.error = msg
                    return ToolResult(content=msg, is_error=True)

                output = stdout.decode(errors="replace")
                err_output = stderr.decode(errors="replace")
                combined = output + (f"\n[stderr]\n{err_output}" if err_output else "")
                is_error = proc.returncode != 0

                span.output = {
                    "returncode": proc.returncode,
                    "stdout_len": len(output),
                    "stderr_len": len(err_output),
                }
                if is_error:
                    span.error = err_output[:200]

                return ToolResult(content=combined.strip(), is_error=is_error)

            except Exception as e:
                span.error = str(e)
                raise ToolError("shell", str(e)) from e
