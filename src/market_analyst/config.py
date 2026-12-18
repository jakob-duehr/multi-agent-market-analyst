"""Runtime configuration, read from environment variables (prefix MAA_) or a .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from market_analyst.usage import Prices


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="MAA_", extra="ignore")

    # "demo" and "hashing" run offline without an API key (scripted output, for demos only)
    llm_provider: Literal["openai", "ollama", "demo"] = "openai"
    chat_model: str = "gpt-4o-mini"
    embedding_provider: Literal["openai", "ollama", "hashing", "fake"] = "openai"
    embedding_model: str = "text-embedding-3-small"
    ollama_base_url: str = "http://localhost:11434"

    qdrant_url: str | None = None
    collection: str = "market_documents"
    data_dir: Path = Path("data")

    tool_transport: Literal["mcp", "local"] = "mcp"
    max_revisions: int = 2
    human_review: bool = True

    # Cost control: model prices in USD per 1M tokens (defaults: gpt-4o-mini) and a budget
    # per analysis. Once it is reached, the reviewer stops requesting further revisions.
    input_price_per_mtok: float = 0.15
    output_price_per_mtok: float = 0.60
    max_cost_per_analysis_usd: float | None = 0.05

    @property
    def prices(self) -> Prices:
        return Prices(self.input_price_per_mtok, self.output_price_per_mtok)

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def key_figures_file(self) -> Path:
        return self.data_dir / "key_figures.csv"


@lru_cache
def get_settings() -> Settings:
    return Settings()
