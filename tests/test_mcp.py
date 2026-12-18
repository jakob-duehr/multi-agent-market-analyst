"""End-to-end test of the MCP server: starts it over stdio and calls its tools."""

import os
from pathlib import Path

from market_analyst.tools import MCPToolProvider

ROOT = Path(__file__).resolve().parents[1]


async def test_mcp_server_tools():
    env = {
        **os.environ,
        "MAA_EMBEDDING_PROVIDER": "fake",
        "MAA_DATA_DIR": str(ROOT / "data"),
    }
    async with MCPToolProvider(env=env) as tools:
        assert tools.tool_names == ["get_key_figures", "search_documents"]

        hits = await tools.search_documents("commercial real estate", k=2)
        assert len(hits) == 2
        assert hits[0]["source"].startswith("doc:")

        figures = await tools.get_key_figures()
        assert figures["npl_ratio"]["value"] == 2.1
