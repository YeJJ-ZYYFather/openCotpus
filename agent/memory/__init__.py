from agent.memory.base import BaseMemory, Message
from agent.memory.in_memory import InMemoryStore
from agent.memory.sqlite import SQLiteMemory


def create_memory(backend: str | None = None) -> BaseMemory:
    from agent.common.config import settings
    b = backend or settings.memory_backend
    if b == "sqlite":
        return SQLiteMemory()
    return InMemoryStore()


__all__ = ["BaseMemory", "Message", "InMemoryStore", "SQLiteMemory", "create_memory"]
