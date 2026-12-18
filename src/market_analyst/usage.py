"""Token usage and cost tracking for every LLM call in the workflow."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Prices:
    """USD per one million tokens. Defaults match gpt-4o-mini; set your model's prices in .env."""

    input_per_mtok: float = 0.15
    output_per_mtok: float = 0.60

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1e6


def usage_entry(step: str, response: Any) -> dict[str, Any]:
    """Read token counts from a LangChain message. Models without usage data count as zero."""
    usage = getattr(response, "usage_metadata", None) or {}
    return {
        "step": step,
        "input_tokens": int(usage.get("input_tokens", 0)),
        "output_tokens": int(usage.get("output_tokens", 0)),
    }


def summarize(entries: Iterable[dict[str, Any]], prices: Prices) -> dict[str, Any]:
    by_step: dict[str, dict[str, int]] = {}
    for entry in entries:
        step = by_step.setdefault(
            entry["step"], {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        )
        step["calls"] += 1
        step["input_tokens"] += entry["input_tokens"]
        step["output_tokens"] += entry["output_tokens"]

    input_tokens = sum(s["input_tokens"] for s in by_step.values())
    output_tokens = sum(s["output_tokens"] for s in by_step.values())
    return {
        "llm_calls": sum(s["calls"] for s in by_step.values()),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(prices.cost(input_tokens, output_tokens), 6),
        "by_step": by_step,
    }
