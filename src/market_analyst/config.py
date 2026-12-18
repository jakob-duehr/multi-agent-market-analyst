"""Runtime configuration, read from environment variables (prefix MAA_) or a .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="MAA_", extra="ignore")

    llm_provider: Literal["openai", "ollama"] = "openai"
    chat_model: str = "gpt-4o-mini"
    embedding_provider: Literal["openai", "ollama", "fake"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    ollama_base_url: str = "http://localhost:11434"

    qdrant_url: str | None = None
    collection: str = "market_documents"
    data_dir: Path = Path("data")

    tool_transport: Literal["mcp", "local"] = "mcp"
    max_revisions: int = 2
    human_review: bool = True

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def key_figures_file(self) -> Path:
        return self.data_dir / "key_figures.csv"


@lru_cache
def get_settings() -> Settings:
    return Settings()
