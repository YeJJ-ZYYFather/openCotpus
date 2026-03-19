from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.common.logger import logger
from agent.tools.base import BaseTool, ToolResult


class ToolRegistry:
    """Manages tool registration and dispatch."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._mcp_manager: Any = None  # lazy import to avoid circular deps

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def register_many(self, tools: list[BaseTool]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list(self) -> list[str]:
        return list(self._tools.keys())

    def to_llm_schemas(self) -> list[dict[str, Any]]:
        return [t.to_llm_schema() for t in self._tools.values()]

    async def execute(self, name: str, input: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(content=f"Unknown tool: {name}", is_error=True)
        return await tool.execute(input)

    async def load_mcp_tools(self, config_path: str | Path | None = None) -> int:
        """Load and register all MCP tools from mcp.config. Returns count."""
        from agent.tools.mcp import MCPManager

        self._mcp_manager = MCPManager()
        mcp_tools = await self._mcp_manager.load_and_connect(config_path)
        self.register_many(mcp_tools)
        logger.info(f"[ToolRegistry] Registered {len(mcp_tools)} MCP tool(s)")
        return len(mcp_tools)

    async def shutdown(self) -> None:
        """Disconnect MCP servers and clean up."""
        if self._mcp_manager:
            await self._mcp_manager.disconnect_all()
            self._mcp_manager = None
