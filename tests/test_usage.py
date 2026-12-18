from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from market_analyst.graph import build_graph
from market_analyst.usage import Prices, summarize, usage_entry

DRAFT = "Margins may fall [doc:rates.md#0] [kpi:net_interest_margin]."


def message(content: str, input_tokens: int, output_tokens: int) -> AIMessage:
    return AIMessage(
        content=content,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


def test_prices_cost():
    assert Prices(0.15, 0.60).cost(1_000_000, 1_000_000) == 0.75
    assert Prices(0.15, 0.60).cost(2_000, 500) == 0.0006


def test_usage_entry_without_metadata_counts_zero():
    assert usage_entry("planner", AIMessage(content="x")) == {
        "step": "planner",
        "input_tokens": 0,
        "output_tokens": 0,
    }


def test_summarize_groups_by_step():
    entries = [
        {"step": "analyst", "input_tokens": 900, "output_tokens": 400},
        {"step": "analyst", "input_tokens": 1000, "output_tokens": 450},
        {"step": "reviewer", "input_tokens": 1300, "output_tokens": 50},
    ]
    summary = summarize(entries, Prices(1.0, 2.0))
    assert summary["llm_calls"] == 3
    assert summary["input_tokens"] == 3200
    assert summary["output_tokens"] == 900
    assert summary["cost_usd"] == 0.005
    assert summary["by_step"]["analyst"] == {
        "calls": 2,
        "input_tokens": 1900,
        "output_tokens": 850,
    }


async def test_graph_records_usage_for_every_llm_call(stub_tools):
    llm = GenericFakeChatModel(
        messages=iter(
            [
                message("policy rate", 150, 40),
                message(DRAFT, 900, 400),
                message("APPROVED", 1300, 5),
            ]
        )
    )
    state = await build_graph(llm, stub_tools).ainvoke({"question": "What does the cut mean?"})

    assert [entry["step"] for entry in state["usage"]] == ["planner", "analyst", "reviewer"]
    summary = summarize(state["usage"], Prices())
    assert summary["input_tokens"] == 2350
    assert summary["output_tokens"] == 445


async def test_budget_stops_further_revisions(stub_tools):
    # Every draft lacks citations, so without a budget the graph would revise twice more.
    llm = GenericFakeChatModel(
        messages=iter(
            [
                message("policy rate", 1000, 100),
                message("Margins will fall.", 1000, 1000),
                message("Margins will fall a lot.", 1000, 1000),
            ]
        )
    )
    expensive = Prices(input_per_mtok=1.0, output_per_mtok=1.0)  # 2,000 tokens = $0.002
    graph = build_graph(llm, stub_tools, max_revisions=2, prices=expensive, max_cost_usd=0.003)
    state = await graph.ainvoke({"question": "What does the cut mean?"})

    assert state["budget_exceeded"] is True
    assert state["revisions"] == 1
    assert [entry["step"] for entry in state["usage"]] == ["planner", "analyst"]
