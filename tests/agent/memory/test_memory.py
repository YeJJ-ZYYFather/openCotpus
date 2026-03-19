from __future__ import annotations

import pytest
from agent.memory.in_memory import InMemoryStore
from agent.memory.sqlite import SQLiteMemory


@pytest.fixture
def in_memory():
    return InMemoryStore()


@pytest.fixture
def sqlite_memory(tmp_path):
    return SQLiteMemory(db_path=tmp_path / "test.db")


@pytest.mark.parametrize("memory_fixture", ["in_memory", "sqlite_memory"])
def test_add_and_get_history(memory_fixture, request):
    memory = request.getfixturevalue(memory_fixture)
    memory.add("user", "hello", session_id="s1")
    memory.add("assistant", "hi there", session_id="s1")
    history = memory.get_history(session_id="s1")
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[1].content == "hi there"


@pytest.mark.parametrize("memory_fixture", ["in_memory", "sqlite_memory"])
def test_clear(memory_fixture, request):
    memory = request.getfixturevalue(memory_fixture)
    memory.add("user", "msg1", session_id="s1")
    memory.clear(session_id="s1")
    assert memory.get_history(session_id="s1") == []


@pytest.mark.parametrize("memory_fixture", ["in_memory", "sqlite_memory"])
def test_get_history_limit(memory_fixture, request):
    memory = request.getfixturevalue(memory_fixture)
    for i in range(10):
        memory.add("user", f"msg{i}", session_id="s1")
    history = memory.get_history(session_id="s1", limit=3)
    assert len(history) == 3
    assert history[-1].content == "msg9"


@pytest.mark.parametrize("memory_fixture", ["in_memory", "sqlite_memory"])
def test_session_isolation(memory_fixture, request):
    memory = request.getfixturevalue(memory_fixture)
    memory.add("user", "session A msg", session_id="A")
    memory.add("user", "session B msg", session_id="B")
    assert len(memory.get_history(session_id="A")) == 1
    assert len(memory.get_history(session_id="B")) == 1


@pytest.mark.parametrize("memory_fixture", ["in_memory", "sqlite_memory"])
def test_list_sessions(memory_fixture, request):
    memory = request.getfixturevalue(memory_fixture)
    memory.add("user", "msg", session_id="alpha")
    memory.add("user", "msg", session_id="beta")
    sessions = memory.list_sessions()
    assert "alpha" in sessions
    assert "beta" in sessions
