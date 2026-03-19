from __future__ import annotations


class OpenCotpusError(Exception):
    """Base exception for all openCotpus errors."""


class ModelError(OpenCotpusError):
    """Raised when a model call fails."""


class ToolError(OpenCotpusError):
    """Raised when a tool execution fails."""

    def __init__(self, tool_name: str, message: str) -> None:
        self.tool_name = tool_name
        super().__init__(f"[{tool_name}] {message}")


class MemoryError(OpenCotpusError):
    """Raised when a memory operation fails."""


class ObservabilityError(OpenCotpusError):
    """Raised when an observability operation fails."""


class ConfigError(OpenCotpusError):
    """Raised when configuration is invalid."""


class SkillError(OpenCotpusError):
    """Raised when a skill operation fails."""
