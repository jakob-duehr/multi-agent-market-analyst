"""How the research agent reaches its tools: in-process, or through the MCP server."""

import json
import os
import sys
from contextlib import AsyncExitStack
from typing import Any, Protocol

from market_analyst.figures import load_key_figures
from market_analyst.knowledge import KnowledgeBase
from market_analyst.types import Evidence, KeyFigure


class ToolProvider(Protocol):
    async def search_documents(self, query: str, k: int = 3) -> list[Evidence]: ...

    async def get_key_figures(self) -> dict[str, KeyFigure]: ...


class LocalToolProvider:
    """Calls the knowledge base directly. Simple and fast, used for tests and local runs."""

    def __init__(self, knowledge: KnowledgeBase, figures: dict[str, KeyFigure]):
        self.knowledge = knowledge
        self.figures = figures

    @classmethod
    def from_settings(cls, settings) -> "LocalToolProvider":
        from market_analyst.knowledge import make_qdrant_client
        from market_analyst.models import make_embeddings

        knowledge = KnowledgeBase(
            make_qdrant_client(settings.qdrant_url), make_embeddings(settings), settings.collection
        )
        knowledge.ingest_directory(settings.documents_dir)
        return cls(knowledge, load_key_figures(settings.key_figures_file))

    async def search_documents(self, query: str, k: int = 3) -> list[Evidence]:
        return self.knowledge.search(query, k)

    async def get_key_figures(self) -> dict[str, KeyFigure]:
        return self.figures


def _as_text(result: Any) -> str:
    """MCP tool results may arrive as a string or as a list of content blocks."""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = []
        for block in result:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(getattr(block, "text", str(block)))
        return "".join(parts)
    return str(result)


class MCPToolProvider:
    """Starts the MCP server as a subprocess (stdio) and calls its tools via langchain-mcp-adapters.

    Use as an async context manager so the session stays open for the provider's lifetime.
    """

    def __init__(self, env: dict[str, str] | None = None):
        self._env = env
        self._stack = AsyncExitStack()
        self._tools: dict[str, Any] = {}

    async def __aenter__(self) -> "MCPToolProvider":
        from langchain_mcp_adapters.client import MultiServerMCPClient
        from langchain_mcp_adapters.tools import load_mcp_tools

        client = MultiServerMCPClient(
            {
                "market": {
                    "command": sys.executable,
                    "args": ["-m", "market_analyst.mcp_server"],
                    "transport": "stdio",
                    "env": self._env if self._env is not None else dict(os.environ),
                }
            }
        )
        session = await self._stack.enter_async_context(client.session("market"))
        self._tools = {tool.name: tool for tool in await load_mcp_tools(session)}
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._stack.aclose()

    @property
    def tool_names(self) -> list[str]:
        return sorted(self._tools)

    async def search_documents(self, query: str, k: int = 3) -> list[Evidence]:
        result = await self._tools["search_documents"].ainvoke({"query": query, "k": k})
        return json.loads(_as_text(result))

    async def get_key_figures(self) -> dict[str, KeyFigure]:
        result = await self._tools["get_key_figures"].ainvoke({})
        return json.loads(_as_text(result))
