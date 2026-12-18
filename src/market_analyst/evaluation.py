"""Offline evaluation: runs the graph on a question set and reports simple quality metrics.

Run with `market-analyst-eval` (needs a configured LLM). Metrics:
- retrieval_recall: share of expected sources that the researcher retrieved
- citation_validity: share of cited ids that exist in the provided evidence or key figures
- keyword_coverage: share of expected terms mentioned in the analysis
- approved: whether the reviewer approved the final draft
"""

import asyncio
import json
from pathlib import Path

from market_analyst.graph import CITATION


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


def score(case: dict, state: dict) -> dict[str, float]:
    retrieved = [item["source"] for item in state.get("evidence", [])]
    known = set(retrieved) | {f"kpi:{name}" for name in state.get("figures", {})}
    draft = state.get("draft", "")
    return {
        "retrieval_recall": retrieval_recall(case.get("expected_sources", []), retrieved),
        "citation_validity": citation_validity(draft, known),
        "keyword_coverage": keyword_coverage(draft, case.get("keywords", [])),
        "approved": float(bool(state.get("approved"))),
    }


async def run(cases_file: Path) -> list[dict[str, float]]:
    from market_analyst.config import get_settings
    from market_analyst.graph import build_graph
    from market_analyst.models import make_chat_model
    from market_analyst.tools import LocalToolProvider

    settings = get_settings()
    graph = build_graph(
        make_chat_model(settings), LocalToolProvider.from_settings(settings), settings.max_revisions
    )
    cases = [
        json.loads(line) for line in cases_file.read_text(encoding="utf-8").splitlines() if line
    ]
    results = []
    for case in cases:
        state = await graph.ainvoke({"question": case["question"]})
        results.append(score(case, state))
        print(f"{case['question'][:60]:<60} {results[-1]}")
    return results


def main() -> None:
    results = asyncio.run(run(Path("eval/questions.jsonl")))
    print("\nAverages:")
    for metric in results[0]:
        print(f"  {metric:<18} {sum(r[metric] for r in results) / len(results):.2f}")


if __name__ == "__main__":
    main()
