"""MCP (Model Context Protocol) client tool.

Loads MCP server configs from ``mcp.config`` (JSON) in the project root
and exposes every remote tool as a first-class ``BaseTool`` so the agent
can call them transparently.

Config format (``mcp.config``):
```json
{
  "mcpServers": {
    "server-name": {
      "command": "npx",
      "args": ["-y", "@some/mcp-server"],
      "env": { "TOKEN": "xxx" }
    }
  }
}
```
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult

from agent.common.exceptions import ToolError
from agent.common.logger import logger
from agent.observability import tracer
from agent.observability.span import SpanKind
from agent.tools.base import BaseTool, ToolResult


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_mcp_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Read ``mcp.config`` and return the ``mcpServers`` mapping."""
    if config_path is None:
        config_path = Path.cwd() / "mcp.config"
    path = Path(config_path)
    if not path.exists():
        logger.debug(f"[MCP] No config found at {path}")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        servers = data.get("mcpServers", {})
        logger.info(f"[MCP] Loaded {len(servers)} server(s) from {path}")
        return servers
    except Exception as exc:
        logger.warning(f"[MCP] Failed to parse {path}: {exc}")
        return {}


# ---------------------------------------------------------------------------
# Single MCP server connection manager
# ---------------------------------------------------------------------------

class MCPConnection:
    """Manages the lifecycle of one MCP server connection."""

    def __init__(self, name: str, params: StdioServerParameters) -> None:
        self.name = name
        self.params = params
        self._session: ClientSession | None = None
        self._cm_stdio: Any = None
        self._cm_session: Any = None
        self._read: Any = None
        self._write: Any = None

    async def connect(self) -> ClientSession:
        """Start the server process and initialize the MCP session."""
        if self._session is not None:
            return self._session

        with tracer.span(
            f"mcp.connect.{self.name}",
            SpanKind.TOOL,
            input_data={"server": self.name, "command": self.params.command},
        ):
            self._cm_stdio = stdio_client(self.params)
            self._read, self._write = await self._cm_stdio.__aenter__()
            self._cm_session = ClientSession(self._read, self._write)
            self._session = await self._cm_session.__aenter__()
            await self._session.initialize()
            logger.info(f"[MCP] Connected to server '{self.name}'")

        return self._session

    @property
    def session(self) -> ClientSession:
        if self._session is None:
            raise RuntimeError(f"MCP server '{self.name}' is not connected")
        return self._session

    async def disconnect(self) -> None:
        """Gracefully shut down the session and server process."""
        try:
            if self._cm_session:
                await self._cm_session.__aexit__(None, None, None)
            if self._cm_stdio:
                await self._cm_stdio.__aexit__(None, None, None)
        except Exception as exc:
            logger.warning(f"[MCP] Error disconnecting '{self.name}': {exc}")
        finally:
            self._session = None
            self._cm_session = None
            self._cm_stdio = None
            logger.info(f"[MCP] Disconnected from server '{self.name}'")


# ---------------------------------------------------------------------------
# MCPTool — wraps a single remote tool exposed by an MCP server
# ---------------------------------------------------------------------------

class MCPTool(BaseTool):
    """Proxy for a tool exposed by a remote MCP server."""

    def __init__(
        self,
        server_name: str,
        tool_name: str,
        tool_description: str,
        tool_input_schema: dict[str, Any],
        connection: MCPConnection,
    ) -> None:
        self._server_name = server_name
        self._tool_name = tool_name
        self._tool_description = tool_description
        self._tool_input_schema = tool_input_schema
        self._connection = connection

    @property
    def name(self) -> str:
        return f"mcp__{self._server_name}__{self._tool_name}"

    @property
    def description(self) -> str:
        return self._tool_description

    @property
    def input_schema(self) -> dict[str, Any]:
        return self._tool_input_schema

    async def execute(self, input: dict[str, Any]) -> ToolResult:
        with tracer.span(
            f"tool.mcp.{self._server_name}.{self._tool_name}",
            SpanKind.TOOL,
            input_data={"server": self._server_name, "tool": self._tool_name, "input": input},
        ) as span:
            try:
                result: CallToolResult = await self._connection.session.call_tool(
                    self._tool_name,
                    arguments=input,
                )
                # Flatten text content blocks into a single string
                content_parts: list[str] = []
                is_error = result.isError or False
                for block in result.content:
                    if hasattr(block, "text"):
                        content_parts.append(block.text)
                    else:
                        content_parts.append(str(block))

                content = "\n".join(content_parts)
                span.output = {"content_length": len(content), "is_error": is_error}
                if is_error:
                    span.error = content[:200]
                return ToolResult(content=content, is_error=is_error)

            except Exception as exc:
                span.error = str(exc)
                raise ToolError(self.name, str(exc)) from exc


# ---------------------------------------------------------------------------
# MCPManager — orchestrates all MCP server connections
# ---------------------------------------------------------------------------

class MCPManager:
    """Load config, connect to all servers, and produce MCPTool instances."""

    def __init__(self) -> None:
        self._connections: dict[str, MCPConnection] = {}
        self._tools: list[MCPTool] = []

    async def load_and_connect(self, config_path: str | Path | None = None) -> list[MCPTool]:
        """Read mcp.config, connect to every server, discover tools."""
        servers = load_mcp_config(config_path)
        if not servers:
            return []

        for server_name, server_cfg in servers.items():
            command = server_cfg.get("command", "")
            args = server_cfg.get("args", [])
            env_overrides = server_cfg.get("env", {})

            # Merge env overrides with current env
            env = {**os.environ, **env_overrides} if env_overrides else None

            params = StdioServerParameters(
                command=command,
                args=args,
                env=env,
            )

            conn = MCPConnection(server_name, params)
            try:
                await conn.connect()
                self._connections[server_name] = conn

                # Discover tools
                tools_response = await conn.session.list_tools()
                for tool in tools_response.tools:
                    mcp_tool = MCPTool(
                        server_name=server_name,
                        tool_name=tool.name,
                        tool_description=tool.description or "",
                        tool_input_schema=tool.inputSchema if hasattr(tool, "inputSchema") else {},
                        connection=conn,
                    )
                    self._tools.append(mcp_tool)
                    logger.info(f"[MCP] Registered tool: {mcp_tool.name}")

            except Exception as exc:
                logger.error(f"[MCP] Failed to connect to '{server_name}': {exc}")

        logger.info(f"[MCP] Total MCP tools registered: {len(self._tools)}")
        return list(self._tools)

    @property
    def tools(self) -> list[MCPTool]:
        return list(self._tools)

    @property
    def connections(self) -> dict[str, MCPConnection]:
        return dict(self._connections)

    async def disconnect_all(self) -> None:
        """Shut down all MCP server connections."""
        for name, conn in self._connections.items():
            await conn.disconnect()
        self._connections.clear()
        self._tools.clear()
        logger.info("[MCP] All servers disconnected")
