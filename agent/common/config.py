from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Model
    default_model_provider: Literal["anthropic", "openai", "ollama"] = "anthropic"
    default_model_id: str = "claude-sonnet-4-6"

    # API Keys
    anthropic_api_key: str = ""
    anthropic_base_url: str = ""
    openai_api_key: str = ""
    openai_base_url: str = ""

    # Memory
    memory_backend: Literal["in_memory", "sqlite"] = "sqlite"
    memory_db_path: Path = Path(".opencotpus/memory.db")

    # Observability
    observability_exporters: str = "sqlite,jsonl,console"
    observability_db_path: Path = Path(".opencotpus/traces.db")
    observability_log_path: Path = Path(".opencotpus/traces.jsonl")
    observability_console_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @property
    def observability_exporter_list(self) -> list[str]:
        return [e.strip() for e in self.observability_exporters.split(",") if e.strip()]

    def ensure_dirs(self) -> None:
        """Create runtime directories if they don't exist."""
        self.memory_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.observability_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.observability_log_path.parent.mkdir(parents=True, exist_ok=True)


# Singleton
settings = Settings()
