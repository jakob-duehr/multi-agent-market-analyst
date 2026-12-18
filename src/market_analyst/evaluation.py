"""Offline evaluation: runs the graph on a question set and reports quality and cost metrics.

Run with `market-analyst-eval` (needs a configured LLM). Metrics per question:
- retrieval_recall: share of expected sources that the researcher retrieved
- citation_validity: share of cited ids that exist in the provided evidence or key figures
- keyword_coverage: share of expected terms mentioned in the analysis
- approved: whether the reviewer approved the final draft
- tokens / cost_usd: total token usage and cost of all LLM calls
"""

import asyncio
import json
from pathlib import Path

from market_analyst.graph import CITATION
from market_analyst.usage import Prices, summarize


def retrieval_recall(expected: list[str], retrieved: list[str]) -> float:
    if not expected:
        return 1.0
    hits = sum(any(r.startswith(e) for r in retrieved) for e in expected)
    return hits / len(expected)


def citation_validity(draft: str, known: set[str]) -> float:
    cited = set(CITATION.findall(draft))
    if not cited:
        return 0.0
    return len(cited & known) / len(cited)


def keyword_coverage(draft: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    text = draft.lower()
    return sum(k.lower() in text for k in keywords) / len(keywords)


def score(case: dict, state: dict, prices: Prices | None = None) -> dict[str, float]:
    retrieved = [item["source"] for item in state.get("evidence", [])]
    known = set(retrieved) | {f"kpi:{name}" for name in state.get("figures", {})}
    draft = state.get("draft", "")
    usage = summarize(state.get("usage", []), prices or Prices())
    return {
        "retrieval_recall": retrieval_recall(case.get("expected_sources", []), retrieved),
        "citation_validity": citation_validity(draft, known),
        "keyword_coverage": keyword_coverage(draft, case.get("keywords", [])),
        "approved": float(bool(state.get("approved"))),
        "tokens": float(usage["input_tokens"] + usage["output_tokens"]),
        "cost_usd": usage["cost_usd"],
    }


async def run(cases_file: Path) -> list[dict[str, float]]:
    from market_analyst.config import get_settings
    from market_analyst.graph import build_graph
    from market_analyst.models import make_chat_model
    from market_analyst.tools import LocalToolProvider

    settings = get_settings()
    graph = build_graph(
        make_chat_model(settings),
        LocalToolProvider.from_settings(settings),
        settings.max_revisions,
        prices=settings.prices,
        max_cost_usd=settings.max_cost_per_analysis_usd,
    )
    cases = [
        json.loads(line) for line in cases_file.read_text(encoding="utf-8").splitlines() if line
    ]
    results = []
    for case in cases:
        state = await graph.ainvoke({"question": case["question"]})
        results.append(score(case, state, settings.prices))
        print(f"{case['question'][:60]:<60} {results[-1]}")
    return results


def main() -> None:
    results = asyncio.run(run(Path("eval/questions.jsonl")))
    print("\nAverages:")
    for metric in results[0]:
        average = sum(r[metric] for r in results) / len(results)
        print(
            f"  {metric:<18} {average:.6f}"
            if metric == "cost_usd"
            else f"  {metric:<18} {average:.2f}"
        )
    total = sum(r["cost_usd"] for r in results)
    print(f"\nTotal cost for {len(results)} questions: ${total:.4f}")


if __name__ == "__main__":
    main()
