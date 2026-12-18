from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from qdrant_client import QdrantClient

from market_analyst.figures import load_key_figures
from market_analyst.knowledge import KnowledgeBase

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def knowledge() -> KnowledgeBase:
    kb = KnowledgeBase(QdrantClient(":memory:"), DeterministicFakeEmbedding(size=64), "test")
    kb.ingest_directory(DATA_DIR / "documents")
    return kb


@pytest.fixture
def figures():
    return load_key_figures(DATA_DIR / "key_figures.csv")


class StubTools:
    """Tool provider with fixed results, so graph tests do not depend on retrieval."""

    def __init__(self):
        self.queries: list[str] = []

    async def search_documents(self, query: str, k: int = 3):
        self.queries.append(query)
        return [{"source": "doc:rates.md#0", "text": "The policy rate was cut to 2.75 percent."}]

    async def get_key_figures(self):
        return {
            "net_interest_margin": {
                "name": "net_interest_margin",
                "value": 1.62,
                "unit": "%",
                "period": "2026-Q3",
                "description": "Net interest margin",
            }
        }


@pytest.fixture
def stub_tools() -> StubTools:
    return StubTools()
