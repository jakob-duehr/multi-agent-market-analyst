from pathlib import Path

from qdrant_client import QdrantClient

from market_analyst.figures import load_key_figures
from market_analyst.graph import build_graph, check_citations
from market_analyst.knowledge import KnowledgeBase
from market_analyst.offline import DemoChatModel, HashingEmbeddings
from market_analyst.tools import LocalToolProvider

DATA = Path(__file__).resolve().parents[1] / "data"


def offline_tools() -> LocalToolProvider:
    knowledge = KnowledgeBase(QdrantClient(":memory:"), HashingEmbeddings(), "demo")
    knowledge.ingest_directory(DATA / "documents")
    return LocalToolProvider(knowledge, load_key_figures(DATA / "key_figures.csv"))


def test_hashing_embeddings_find_keyword_matches():
    tools = offline_tools()
    hits = tools.knowledge.search("commercial real estate refinancing", k=1)
    assert hits[0]["source"].startswith("doc:commercial_real_estate_outlook.md")


async def test_demo_model_runs_the_whole_graph_offline():
    graph = build_graph(DemoChatModel(), offline_tools())
    state = await graph.ainvoke(
        {"question": "How does the latest policy rate cut affect our net interest margin?"}
    )

    assert state["approved"] is True
    assert state["revisions"] == 0
    assert check_citations(state["draft"], state["evidence"], state["figures"]) == ""
    assert "[kpi:net_interest_margin]" in state["draft"]
    assert all(entry["input_tokens"] > 0 for entry in state["usage"])


async def test_demo_reviewer_rejects_drafts_without_citations():
    from langchain_core.messages import HumanMessage, SystemMessage

    from market_analyst.graph import REVIEWER_PROMPT

    response = await DemoChatModel().ainvoke(
        [SystemMessage(REVIEWER_PROMPT), HumanMessage("Analysis to review:\nNo sources here.")]
    )
    assert response.content != "APPROVED"
