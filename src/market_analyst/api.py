"""REST API around the agent graph. Start with `uvicorn market_analyst.api:app`.

With human review enabled (default), an analysis is created in status `pending_review` and is
only released after a person approves or edits it:

    POST /analyses                      start an analysis, returns its id
    GET  /analyses/{id}                 current status and draft
    POST /analyses/{id}/decision        approve, edit or reject the draft
"""

import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field, model_validator

from market_analyst.config import get_settings
from market_analyst.graph import CITATION, build_graph
from market_analyst.models import make_chat_model
from market_analyst.tools import LocalToolProvider, MCPToolProvider
from market_analyst.usage import Prices, summarize

Status = Literal["pending_review", "released", "completed"]


class AnalyzeRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000)


class Decision(BaseModel):
    action: Literal["approve", "edit", "reject"]
    reviewer: str | None = Field(default=None, max_length=100)
    feedback: str | None = Field(default=None, max_length=2000)
    text: str | None = Field(default=None, max_length=20000)

    @model_validator(mode="after")
    def check_required_fields(self) -> "Decision":
        if self.action == "reject" and not self.feedback:
            raise ValueError("A rejection needs feedback for the analyst.")
        if self.action == "edit" and not self.text:
            raise ValueError("An edit needs the corrected text.")
        return self


class AnalysisResponse(BaseModel):
    id: str
    status: Status
    analysis: str
    approved_by_reviewer: bool
    revisions: int
    sources: list[str]
    plan: list[str]
    review_log: list[dict[str, Any]]
    usage: dict[str, Any]
    budget_exceeded: bool


def _config(analysis_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": analysis_id}}


async def _response(graph: Any, analysis_id: str, prices: Prices) -> AnalysisResponse:
    snapshot = await graph.aget_state(_config(analysis_id))
    state = snapshot.values
    if not state:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    if "human_review" in snapshot.next:
        status: Status = "pending_review"
    elif state.get("released"):
        status = "released"
    else:
        status = "completed"  # human review disabled
    draft = state.get("draft", "")
    return AnalysisResponse(
        id=analysis_id,
        status=status,
        analysis=draft,
        approved_by_reviewer=state.get("approved", False),
        revisions=state.get("revisions", 0),
        sources=sorted(set(CITATION.findall(draft))),
        plan=state.get("plan", []),
        review_log=state.get("review_log", []),
        usage=summarize(state.get("usage", []), prices),
        budget_exceeded=state.get("budget_exceeded", False),
    )


def create_app(graph: Any | None = None, prices: Prices | None = None) -> FastAPI:
    """Pass a prebuilt graph (e.g. in tests); otherwise one is built from settings at startup.

    The graph must be compiled with a checkpointer, because the API reads results back by id.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with AsyncExitStack() as stack:
            if graph is not None:
                app.state.graph = graph
                app.state.prices = prices or Prices()
            else:
                settings = get_settings()
                if settings.tool_transport == "mcp":
                    tools = await stack.enter_async_context(MCPToolProvider())
                else:
                    tools = LocalToolProvider.from_settings(settings)
                app.state.prices = settings.prices
                app.state.graph = build_graph(
                    make_chat_model(settings),
                    tools,
                    settings.max_revisions,
                    human_review=settings.human_review,
                    checkpointer=InMemorySaver(),
                    prices=settings.prices,
                    max_cost_usd=settings.max_cost_per_analysis_usd,
                )
            yield

    app = FastAPI(title="Multi-Agent Market Analyst", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/analyses", response_model=AnalysisResponse, status_code=201)
    async def create_analysis(request: AnalyzeRequest) -> AnalysisResponse:
        analysis_id = str(uuid.uuid4())
        try:
            await app.state.graph.ainvoke({"question": request.question}, _config(analysis_id))
        except Exception as error:  # surface LLM or tool errors as a clean 502
            raise HTTPException(status_code=502, detail=f"Analysis failed: {error}") from error
        return await _response(app.state.graph, analysis_id, app.state.prices)

    @app.get("/analyses/{analysis_id}", response_model=AnalysisResponse)
    async def get_analysis(analysis_id: str) -> AnalysisResponse:
        return await _response(app.state.graph, analysis_id, app.state.prices)

    @app.post("/analyses/{analysis_id}/decision", response_model=AnalysisResponse)
    async def decide(analysis_id: str, decision: Decision) -> AnalysisResponse:
        current = await _response(app.state.graph, analysis_id, app.state.prices)
        if current.status != "pending_review":
            raise HTTPException(status_code=409, detail="This analysis is not waiting for review.")
        try:
            await app.state.graph.ainvoke(
                Command(resume=decision.model_dump(exclude_none=True)), _config(analysis_id)
            )
        except Exception as error:
            raise HTTPException(status_code=502, detail=f"Revision failed: {error}") from error
        return await _response(app.state.graph, analysis_id, app.state.prices)

    return app


app = create_app()
