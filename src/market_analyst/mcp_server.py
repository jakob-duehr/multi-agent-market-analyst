"""MCP server exposing the knowledge base and key figures as tools.

Any MCP client (the research agent, Claude Desktop, an IDE) can use these tools.
Run it with `market-analyst-mcp` (stdio transport).
"""

import json

from mcp.server.fastmcp import FastMCP

from market_analyst.config import get_settings
from market_analyst.figures import load_key_figures
from market_analyst.knowledge import KnowledgeBase, make_qdrant_client
from market_analyst.models import make_embeddings
from market_analyst.types import KeyFigure

mcp = FastMCP("market-analyst", log_level="WARNING")

_knowledge: KnowledgeBase | None = None
_figures: dict[str, KeyFigure] | None = None


def _load() -> tuple[KnowledgeBase, dict[str, KeyFigure]]:
    global _knowledge, _figures
    if _knowledge is None or _figures is None:
        settings = get_settings()
        _knowledge = KnowledgeBase(
            make_qdrant_client(settings.qdrant_url),
            make_embeddings(settings),
            settings.collection,
        )
        _knowledge.ingest_directory(settings.documents_dir)
        _figures = load_key_figures(settings.key_figures_file)
    return _knowledge, _figures


@mcp.tool()
def search_documents(query: str, k: int = 3) -> str:
    """Semantic search over market documents. Returns JSON: [{"source": ..., "text": ...}]."""
    knowledge, _ = _load()
    return json.dumps(knowledge.search(query, k), ensure_ascii=False)


@mcp.tool()
def get_key_figures() -> str:
    """Return the bank's current key figures as JSON, keyed by figure name."""
    _, figures = _load()
    return json.dumps(figures, ensure_ascii=False)


def main() -> None:
    _load()
    mcp.run()


if __name__ == "__main__":
    main()
