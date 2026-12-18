"""Offline demo: one analysis through the real API, MCP server and human review, no API key.

Run with `market-analyst-demo` (add `--svg docs/demo.svg` to save a screenshot).
The analysis text comes from the scripted `DemoChatModel`; everything else runs for real.
"""

import argparse
import os
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

DEFAULT_QUESTION = "What risks does the commercial real estate market pose for our NPL ratio?"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
STATUS_STYLE = {"pending_review": "bold yellow", "released": "bold green", "completed": "bold"}


def _configure_offline() -> None:
    os.environ.setdefault("MAA_LLM_PROVIDER", "demo")
    os.environ.setdefault("MAA_EMBEDDING_PROVIDER", "hashing")
    os.environ.setdefault("MAA_TOOL_TRANSPORT", "mcp")
    os.environ.setdefault("MAA_HUMAN_REVIEW", "true")
    if DATA_DIR.exists():
        os.environ.setdefault("MAA_DATA_DIR", str(DATA_DIR))


def _usage_table(usage: dict) -> Table:
    table = Table(box=box.SIMPLE_HEAD, pad_edge=False)
    table.add_column("Agent")
    table.add_column("Calls", justify="right")
    table.add_column("Input tokens", justify="right")
    table.add_column("Output tokens", justify="right")
    for step, values in usage["by_step"].items():
        table.add_row(
            step,
            str(values["calls"]),
            f"{values['input_tokens']:,}",
            f"{values['output_tokens']:,}",
        )
    table.add_row(
        "[bold]total",
        f"[bold]{usage['llm_calls']}",
        f"[bold]{usage['input_tokens']:,}",
        f"[bold]{usage['output_tokens']:,}",
    )
    return table


def _usage(usage: dict) -> Group:
    note = Text(
        f"Cost at gpt-4o-mini prices: ${usage['cost_usd']:.6f}  "
        "(token counts estimated in demo mode)",
        style="dim",
    )
    return Group(_usage_table(usage), note)


def _decision_panel(title: str, body: dict) -> Panel:
    entry = body["review_log"][-1]
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim")
    grid.add_column()
    grid.add_row("status", Text(body["status"], style=STATUS_STYLE.get(body["status"], "")))
    grid.add_row("human decision", f"{entry['action']} by {entry['reviewer']} at {entry['at']}")
    grid.add_row(
        "released text", "unchanged draft from step 1" if entry["action"] == "approve" else "edited"
    )
    return Panel(grid, title=title, title_align="left")


def _analysis_panel(title: str, body: dict) -> Panel:
    status = Text(body["status"], style=STATUS_STYLE.get(body["status"], ""))
    header = Table.grid(padding=(0, 2))
    header.add_column(style="dim")
    header.add_column()
    header.add_row("status", status)
    header.add_row("plan", "\n".join(f"- {query}" for query in body["plan"]))
    header.add_row("reviewer agent", "approved" if body["approved_by_reviewer"] else "not approved")
    header.add_row("cited sources", "\n".join(body["sources"]))
    if body["review_log"]:
        entry = body["review_log"][-1]
        header.add_row(
            "human decision", f"{entry['action']} by {entry['reviewer']} at {entry['at']}"
        )
    analysis = Panel(
        Text(body["analysis"]), title="analysis", title_align="left", border_style="dim"
    )
    return Panel(Group(header, analysis, _usage(body["usage"])), title=title, title_align="left")


def run(question: str, console: Console) -> None:
    _configure_offline()
    from fastapi.testclient import TestClient

    from market_analyst.api import create_app
    from market_analyst.config import get_settings

    get_settings.cache_clear()
    console.print(
        Panel(
            "[bold]Multi-Agent Market Analyst[/bold]  ·  offline demo\n"
            "[dim]LangGraph agents · RAG on Qdrant · tools via MCP · "
            "human review · cost tracking[/]",
            border_style="cyan",
        )
    )
    with TestClient(create_app()) as client:
        console.print(f"\n[bold cyan]1  POST /analyses[/]  {question}")
        created = client.post("/analyses", json={"question": question}).json()
        console.print(_analysis_panel(f"analysis {created['id'][:8]}", created))

        decision = {"action": "approve", "reviewer": "risk.controlling"}
        console.print(
            f"\n[bold cyan]2  POST /analyses/{created['id'][:8]}…/decision[/]  {decision}"
        )
        released = client.post(f"/analyses/{created['id']}/decision", json=decision).json()
        console.print(_decision_panel(f"analysis {created['id'][:8]}", released))

    console.print(
        "\n[dim]Demo mode: the analysis text comes from a scripted offline model "
        "(MAA_LLM_PROVIDER=demo) that assembles sentences from the retrieved sources. Retrieval, "
        "the MCP server, the citation check, human review and cost tracking run for real. "
        "All data is fictional.[/]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--svg", type=Path, help="save the console output as an SVG screenshot")
    args = parser.parse_args()

    console = Console(record=bool(args.svg), width=104)
    run(args.question, console)
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        console.save_svg(str(args.svg), title="market-analyst-demo")
        console.print(f"\nSaved screenshot to {args.svg}")


if __name__ == "__main__":
    main()
