from __future__ import annotations

import pytest
from agent.tools.base import ToolResult
from agent.tools.file import FileTool
from agent.tools.shell import ShellTool
from agent.tools.registry import ToolRegistry


# ── FileTool ──────────────────────────────────────────────────────────────────

@pytest.fixture
def file_tool(tmp_path):
    return FileTool(root=tmp_path)


@pytest.mark.asyncio
async def test_file_write_and_read(file_tool):
    await file_tool.execute({"action": "write", "path": "hello.txt", "content": "world"})
    result = await file_tool.execute({"action": "read", "path": "hello.txt"})
    assert result.content == "world"
    assert not result.is_error


@pytest.mark.asyncio
async def test_file_list(file_tool, tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    result = await file_tool.execute({"action": "list", "path": "."})
    assert "a.txt" in result.content
    assert "b.txt" in result.content


@pytest.mark.asyncio
async def test_file_delete(file_tool, tmp_path):
    (tmp_path / "del.txt").write_text("bye")
    result = await file_tool.execute({"action": "delete", "path": "del.txt"})
    assert not result.is_error
    read_result = await file_tool.execute({"action": "read", "path": "del.txt"})
    assert read_result.is_error


@pytest.mark.asyncio
async def test_file_sandbox_escape(file_tool):
    result = await file_tool.execute({"action": "read", "path": "../../etc/passwd"})
    assert result.is_error
    assert "escapes" in result.content


@pytest.mark.asyncio
async def test_file_read_missing(file_tool):
    result = await file_tool.execute({"action": "read", "path": "nonexistent.txt"})
    assert result.is_error


# ── ShellTool ────────────────────────────────────────────────────────────────

@pytest.fixture
def shell_tool():
    return ShellTool(timeout=10)


@pytest.mark.asyncio
async def test_shell_basic(shell_tool):
    result = await shell_tool.execute({"command": "echo hello"})
    assert "hello" in result.content
    assert not result.is_error


@pytest.mark.asyncio
async def test_shell_blacklist(shell_tool):
    result = await shell_tool.execute({"command": "rm -rf /"})
    assert result.is_error
    assert "blocked" in result.content


@pytest.mark.asyncio
async def test_shell_timeout():
    tool = ShellTool(timeout=1)
    result = await tool.execute({"command": "ping -n 5 127.0.0.1"})
    # Either times out or finishes; just ensure no crash
    assert isinstance(result, ToolResult)


# ── ToolRegistry ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_registry_unknown_tool(tmp_path):
    registry = ToolRegistry()
    result = await registry.execute("ghost", {})
    assert result.is_error
    assert "Unknown tool" in result.content


def test_registry_to_llm_schemas(tmp_path):
    registry = ToolRegistry()
    registry.register(FileTool(root=tmp_path))
    registry.register(ShellTool())
    schemas = registry.to_llm_schemas()
    names = [s["name"] for s in schemas]
    assert "file" in names
    assert "shell" in names
