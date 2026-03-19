"""Tests for MCP client tool."""
from __future__ import annotations

import json
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from agent.tools.mcp import (
    MCPConnection,
    MCPManager,
    MCPTool,
    load_mcp_config,
)
from agent.tools.base import ToolResult


# ---------------------------------------------------------------------------
# load_mcp_config
# ---------------------------------------------------------------------------


class TestLoadMCPConfig:
    def test_returns_empty_when_no_file(self, tmp_path: Path):
        result = load_mcp_config(tmp_path / "nonexistent.json")
        assert result == {}

    def test_loads_valid_config(self, tmp_path: Path):
        config_file = tmp_path / "mcp.config"
        config_file.write_text(json.dumps({
            "mcpServers": {
                "server-a": {"command": "echo", "args": ["hello"]},
                "server-b": {"command": "cat", "args": []},
            }
        }))
        result = load_mcp_config(config_file)
        assert len(result) == 2
        assert "server-a" in result
        assert result["server-a"]["command"] == "echo"

    def test_returns_empty_on_invalid_json(self, tmp_path: Path):
        config_file = tmp_path / "mcp.config"
        config_file.write_text("{invalid json")
        result = load_mcp_config(config_file)
        assert result == {}

    def test_returns_empty_when_no_mcp_servers_key(self, tmp_path: Path):
        config_file = tmp_path / "mcp.config"
        config_file.write_text(json.dumps({"other": "data"}))
        result = load_mcp_config(config_file)
        assert result == {}


# ---------------------------------------------------------------------------
# MCPTool
# ---------------------------------------------------------------------------


class TestMCPTool:
    def _make_tool(self, connection: MCPConnection | None = None) -> MCPTool:
        conn = connection or MagicMock(spec=MCPConnection)
        return MCPTool(
            server_name="test-server",
            tool_name="do_something",
            tool_description="Does something useful",
            tool_input_schema={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            connection=conn,
        )

    def test_name_includes_server_and_tool(self):
        tool = self._make_tool()
        assert tool.name == "mcp__test-server__do_something"

    def test_description(self):
        tool = self._make_tool()
        assert tool.description == "Does something useful"

    def test_input_schema(self):
        tool = self._make_tool()
        assert tool.input_schema["type"] == "object"
        assert "query" in tool.input_schema["properties"]

    def test_to_llm_schema(self):
        tool = self._make_tool()
        schema = tool.to_llm_schema()
        assert schema["name"] == "mcp__test-server__do_something"
        assert schema["description"] == "Does something useful"
        assert "input_schema" in schema

    @pytest.mark.asyncio
    async def test_execute_success(self):
        conn = MagicMock(spec=MCPConnection)

        # Mock the session and call_tool response
        mock_block = MagicMock()
        mock_block.text = "tool result content"
        mock_result = MagicMock()
        mock_result.isError = False
        mock_result.content = [mock_block]

        mock_session = AsyncMock()
        mock_session.call_tool = AsyncMock(return_value=mock_result)
        conn.session = mock_session

        tool = self._make_tool(connection=conn)
        result = await tool.execute({"query": "test"})

        assert isinstance(result, ToolResult)
        assert result.content == "tool result content"
        assert result.is_error is False
        mock_session.call_tool.assert_awaited_once_with("do_something", arguments={"query": "test"})

    @pytest.mark.asyncio
    async def test_execute_error_result(self):
        conn = MagicMock(spec=MCPConnection)

        mock_block = MagicMock()
        mock_block.text = "something went wrong"
        mock_result = MagicMock()
        mock_result.isError = True
        mock_result.content = [mock_block]

        mock_session = AsyncMock()
        mock_session.call_tool = AsyncMock(return_value=mock_result)
        conn.session = mock_session

        tool = self._make_tool(connection=conn)
        result = await tool.execute({"query": "bad"})

        assert result.is_error is True
        assert "something went wrong" in result.content


# ---------------------------------------------------------------------------
# MCPManager
# ---------------------------------------------------------------------------


class TestMCPManager:
    @pytest.mark.asyncio
    async def test_load_empty_config(self, tmp_path: Path):
        config_file = tmp_path / "mcp.config"
        config_file.write_text(json.dumps({"mcpServers": {}}))

        manager = MCPManager()
        tools = await manager.load_and_connect(config_file)
        assert tools == []

    @pytest.mark.asyncio
    async def test_load_no_config_file(self, tmp_path: Path):
        manager = MCPManager()
        tools = await manager.load_and_connect(tmp_path / "nonexistent.json")
        assert tools == []

    @pytest.mark.asyncio
    async def test_disconnect_all(self):
        manager = MCPManager()
        conn = MagicMock(spec=MCPConnection)
        conn.disconnect = AsyncMock()
        manager._connections["test"] = conn

        await manager.disconnect_all()
        conn.disconnect.assert_awaited_once()
        assert len(manager._connections) == 0
        assert len(manager._tools) == 0


# ---------------------------------------------------------------------------
# ToolRegistry MCP integration
# ---------------------------------------------------------------------------


class TestToolRegistryMCP:
    @pytest.mark.asyncio
    async def test_load_mcp_tools_no_config(self, tmp_path: Path):
        from agent.tools.registry import ToolRegistry

        registry = ToolRegistry()
        count = await registry.load_mcp_tools(tmp_path / "nonexistent.json")
        assert count == 0

    @pytest.mark.asyncio
    async def test_shutdown_without_mcp(self):
        from agent.tools.registry import ToolRegistry

        registry = ToolRegistry()
        await registry.shutdown()  # should not raise
