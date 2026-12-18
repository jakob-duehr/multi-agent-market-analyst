"""REST API around the agent graph. Start with `uvicorn market_analyst.api:app`."""

from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from market_analyst.config import get_settings
from market_analyst.graph import CITATION, build_graph
from market_analyst.models import make_chat_model
from market_analyst.tools import LocalToolProvider, MCPToolProvider


class AnalyzeRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000)


class AnalyzeResponse(BaseModel):
    analysis: str
    approved: bool
    revisions: int
    sources: list[str]
    plan: list[str]


def create_app(graph: Any | None = None) -> FastAPI:
    """Pass a prebuilt graph (e.g. in tests); otherwise one is built from settings at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with AsyncExitStack() as stack:
            if graph is not None:
                app.state.graph = graph
            else:
                settings = get_settings()
                if settings.tool_transport == "mcp":
                    tools = await stack.enter_async_context(MCPToolProvider())
                else:
                    tools = LocalToolProvider.from_settings(settings)
                app.state.graph = build_graph(
                    make_chat_model(settings), tools, settings.max_revisions
                )
            yield

    app = FastAPI(title="Multi-Agent Market Analyst", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/analyze", response_model=AnalyzeResponse)
    async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
        try:
            state = await app.state.graph.ainvoke({"question": request.question})
        except Exception as error:  # surface LLM or tool errors as a clean 502
            raise HTTPException(status_code=502, detail=f"Analysis failed: {error}") from error
        draft = state.get("draft", "")
        return AnalyzeResponse(
            analysis=draft,
            approved=state.get("approved", False),
            revisions=state.get("revisions", 0),
            sources=sorted(set(CITATION.findall(draft))),
            plan=state.get("plan", []),
        )

    return app


app = create_app()
