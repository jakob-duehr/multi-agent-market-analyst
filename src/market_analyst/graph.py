"""The multi-agent workflow, built as a LangGraph state graph.

planner -> researcher -> analyst -> reviewer --(approved or limit reached)--> human_review -> END
                            ^            |                                          |
                            +-- revise --+                                          |
                            +---------------- rejected by the human ----------------+

- planner:      splits the question into focused sub-questions (LLM)
- researcher:   retrieves documents and key figures via the tool provider (MCP or local, no LLM)
- analyst:      writes the analysis and must cite every claim with a source id (LLM)
- reviewer:     guardrail. A rule check rejects drafts with missing or unknown citations,
                then an LLM review checks that the claims are supported (LLM)
- human_review: pauses the graph (LangGraph interrupt) until a person approves, edits or
                rejects the draft. Optional; needs a checkpointer to store the paused state.
"""

import operator
import re
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from market_analyst.tools import ToolProvider
from market_analyst.types import Evidence, KeyFigure
from market_analyst.usage import Prices, summarize, usage_entry

CITATION = re.compile(r"\[((?:doc|kpi):[^\]\s]+)\]")
MAX_SUBQUESTIONS = 4

PLANNER_PROMPT = (
    "You plan research for a bank's risk controlling team. Split the user's question into at most "
    f"{MAX_SUBQUESTIONS} short, focused search queries about market developments. "
    "Return one query per line, without numbering or extra text."
)

ANALYST_PROMPT = (
    "You are a financial analyst. Answer the question using ONLY the evidence and key figures "
    "provided. Explain how the market developments may affect the listed key figures. "
    "Cite every factual sentence with its source id in square brackets, e.g. [doc:file.md#0] "
    "or [kpi:cet1_ratio]. If the evidence is insufficient, say so. Answer in the language of "
    "the question."
)

REVIEWER_PROMPT = (
    "You review an analysis for a bank. Check that every claim is supported by the cited "
    "evidence and that no figures are invented. If the analysis is acceptable, reply with "
    "exactly APPROVED. Otherwise reply with a short list of concrete problems."
)


class AnalysisState(TypedDict, total=False):
    question: str
    plan: list[str]
    evidence: list[Evidence]
    figures: dict[str, KeyFigure]
    draft: str
    feedback: str
    approved: bool
    revisions: int
    released: bool
    review_log: Annotated[list[dict[str, Any]], operator.add]
    usage: Annotated[list[dict[str, Any]], operator.add]
    budget_exceeded: bool


def format_context(evidence: list[Evidence], figures: dict[str, KeyFigure]) -> str:
    lines = ["Evidence:"]
    lines += [f"[{item['source']}] {item['text']}" for item in evidence]
    lines.append("\nKey figures:")
    lines += [
        f"[kpi:{name}] {fig['description']}: {fig['value']} {fig['unit']} ({fig['period']})"
        for name, fig in figures.items()
    ]
    return "\n".join(lines)


def check_citations(draft: str, evidence: list[Evidence], figures: dict[str, KeyFigure]) -> str:
    """Rule-based guardrail. Returns an empty string if the citations are fine, else feedback."""
    cited = set(CITATION.findall(draft))
    if not cited:
        return "The analysis contains no citations. Cite every claim with a source id."
    known = {item["source"] for item in evidence} | {f"kpi:{name}" for name in figures}
    unknown = sorted(cited - known)
    if unknown:
        return f"These citations do not match any provided source: {', '.join(unknown)}."
    return ""


def build_graph(
    llm: BaseChatModel,
    tools: ToolProvider,
    max_revisions: int = 2,
    k: int = 3,
    human_review: bool = False,
    checkpointer: BaseCheckpointSaver | None = None,
    prices: Prices | None = None,
    max_cost_usd: float | None = None,
):
    """Build the workflow.

    With `human_review=True` the graph pauses before release. Run it with a `thread_id` in the
    config and resume with `Command(resume={"action": "approve" | "edit" | "reject", ...})`.

    Every LLM call records its token usage in `state["usage"]`. With `max_cost_usd`, the
    reviewer stops sending drafts back once the analysis has cost that much.
    """
    prices = prices or Prices()

    async def planner(state: AnalysisState) -> AnalysisState:
        response = await llm.ainvoke(
            [SystemMessage(PLANNER_PROMPT), HumanMessage(state["question"])]
        )
        queries = [line.strip(" -*\t") for line in str(response.content).splitlines()]
        plan = [q for q in queries if q][:MAX_SUBQUESTIONS] or [state["question"]]
        return {"plan": plan, "revisions": 0, "usage": [usage_entry("planner", response)]}

    async def researcher(state: AnalysisState) -> AnalysisState:
        evidence: dict[str, Evidence] = {}
        for query in state["plan"]:
            for item in await tools.search_documents(query, k):
                evidence.setdefault(item["source"], item)
        figures = await tools.get_key_figures()
        return {"evidence": list(evidence.values()), "figures": figures}

    async def analyst(state: AnalysisState) -> AnalysisState:
        messages = [
            SystemMessage(ANALYST_PROMPT),
            HumanMessage(
                f"Question: {state['question']}\n\n"
                f"{format_context(state['evidence'], state['figures'])}"
            ),
        ]
        if state.get("feedback"):
            messages.append(
                HumanMessage(
                    f"Your previous draft:\n{state['draft']}\n\n"
                    f"Reviewer feedback:\n{state['feedback']}\n\nWrite an improved version."
                )
            )
        response = await llm.ainvoke(messages)
        return {"draft": str(response.content), "usage": [usage_entry("analyst", response)]}

    async def reviewer(state: AnalysisState) -> AnalysisState:
        revisions = state.get("revisions", 0)
        new_usage: list[dict[str, Any]] = []
        feedback = check_citations(state["draft"], state["evidence"], state["figures"])
        if not feedback:
            response = await llm.ainvoke(
                [
                    SystemMessage(REVIEWER_PROMPT),
                    HumanMessage(
                        f"{format_context(state['evidence'], state['figures'])}\n\n"
                        f"Analysis to review:\n{state['draft']}"
                    ),
                ]
            )
            new_usage.append(usage_entry("reviewer", response))
            verdict = str(response.content).strip()
            if verdict.upper().startswith("APPROVED"):
                return {
                    "approved": True,
                    "feedback": "",
                    "revisions": revisions,
                    "usage": new_usage,
                }
            feedback = verdict

        spent = summarize([*state.get("usage", []), *new_usage], prices)["cost_usd"]
        return {
            "approved": False,
            "feedback": feedback,
            "revisions": revisions + 1,
            "usage": new_usage,
            "budget_exceeded": max_cost_usd is not None and spent >= max_cost_usd,
        }

    async def human(state: AnalysisState) -> AnalysisState:
        # Everything before interrupt() runs again on resume, so keep this part side-effect free.
        decision = interrupt(
            {
                "draft": state["draft"],
                "approved_by_reviewer": state.get("approved", False),
                "sources": sorted(set(CITATION.findall(state["draft"]))),
            }
        )
        action = decision.get("action")
        entry = {
            "action": action,
            "reviewer": decision.get("reviewer") or "unknown",
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if action == "approve":
            return {"released": True, "review_log": [entry]}
        if action == "edit":
            entry["original_draft"] = state["draft"]
            return {"draft": decision["text"], "released": True, "review_log": [entry]}
        if action == "reject":
            entry["feedback"] = decision["feedback"]
            return {
                "released": False,
                "approved": False,
                "feedback": f"Human reviewer: {decision['feedback']}",
                "review_log": [entry],
            }
        raise ValueError(f"Unknown review action: {action!r}")

    def after_review(state: AnalysisState) -> str:
        done = (
            state.get("approved")
            or state.get("revisions", 0) > max_revisions
            or state.get("budget_exceeded")
        )
        if done:
            return "human_review" if human_review else END
        return "analyst"

    def after_human(state: AnalysisState) -> str:
        return END if state.get("released") else "analyst"

    graph = StateGraph(AnalysisState)
    graph.add_node("planner", planner)
    graph.add_node("researcher", researcher)
    graph.add_node("analyst", analyst)
    graph.add_node("reviewer", reviewer)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "reviewer")

    if not human_review:
        graph.add_conditional_edges("reviewer", after_review, ["analyst", END])
        return graph.compile(checkpointer=checkpointer)

    graph.add_node("human_review", human)
    graph.add_conditional_edges("reviewer", after_review, ["analyst", "human_review"])
    graph.add_conditional_edges("human_review", after_human, ["analyst", END])
    # A paused run must be stored somewhere. In-memory is fine for a demo;
    # use a persistent saver (e.g. Postgres) in production.
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
