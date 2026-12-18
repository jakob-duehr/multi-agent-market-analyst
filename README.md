# Multi-Agent Market Analyst

A multi-agent LLM system that reads market news and estimates how they may affect a bank's key figures. Built with **LangGraph**, **RAG** on **Qdrant**, an **MCP** tool server and a **FastAPI** service.

Example question: *"What risks does the commercial real estate market pose for our NPL ratio?"*
The agents plan the research, retrieve evidence through MCP tools, write an analysis in which every claim cites its source, and a reviewer agent rejects drafts with missing or invented citations.

> The sample documents and key figures in `data/` are **fictional** ("Exampleland", "Example Bank AG"). Replace them with your own public sources.

## Architecture

```mermaid
flowchart LR
    U[Client] -->|POST /analyze| API[FastAPI]
    API --> G

    subgraph G[LangGraph workflow]
        P[Planner<br/>LLM] --> R[Researcher<br/>tools only]
        R --> A[Analyst<br/>LLM]
        A --> V{Reviewer<br/>citation check + LLM}
        V -->|revise| A
    end

    R -->|MCP over stdio| M[MCP server]
    M --> Q[(Qdrant<br/>vector store)]
    M --> K[(Key figures<br/>CSV)]
    V -->|approved or limit reached| API
```

| Agent | Role | Uses an LLM |
| --- | --- | --- |
| Planner | Splits the question into up to four focused search queries | yes |
| Researcher | Calls `search_documents` and `get_key_figures` for each query | no |
| Analyst | Writes the analysis; every claim must cite `[doc:...]` or `[kpi:...]` | yes |
| Reviewer | Guardrail: rule-based citation check, then an LLM review; sends the draft back up to `MAA_MAX_REVISIONS` times | yes |

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # add your OPENAI_API_KEY, or switch to Ollama
uv sync
uv run uvicorn market_analyst.api:app --reload
```

```bash
curl -X POST localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"question": "How does the latest rate cut affect our net interest margin?"}'
```

The response contains the analysis, the cited sources, the research plan, the number of revisions and whether the reviewer approved the result.

**With Docker** (API plus a Qdrant server):

```bash
docker compose up --build
```

**Local models instead of OpenAI:** set `MAA_LLM_PROVIDER=ollama` and `MAA_EMBEDDING_PROVIDER=ollama` in `.env` (see `.env.example`).

## Using the MCP server on its own

The tools are a standard MCP server, so any MCP client can use them, for example Claude Desktop or an IDE:

```json
{
  "mcpServers": {
    "market-analyst": {
      "command": "uv",
      "args": ["--directory", "/path/to/multi-agent-market-analyst", "run", "market-analyst-mcp"]
    }
  }
}
```

## Evaluation

```bash
uv run market-analyst-eval
```

Runs the questions in `eval/questions.jsonl` and reports retrieval recall, citation validity, keyword coverage and the approval rate.

## Development

```bash
uv run pytest        # tests use fake models and embeddings, no API key needed
uv run ruff check .
uv run ruff format .
```

CI runs lint and tests on Python 3.11 and 3.12 for every push and pull request.

## Design decisions

- **Researcher without an LLM.** Retrieval is deterministic: every sub-question is searched, results are de-duplicated by source id. This keeps cost low and makes the evidence reproducible.
- **Citations as a hard rule.** The reviewer first checks with a regular expression that every cited id exists in the evidence. Only drafts that pass go to the more expensive LLM review.
- **MCP as the tool boundary.** The agents reach data only through MCP tools, so the same tools can be reused by other clients and swapped for real data sources without touching the graph. A local in-process provider (`MAA_TOOL_TRANSPORT=local`) exists for tests and quick runs.
- **Provider-agnostic models.** Chat models and embeddings come from factories, so OpenAI and local Ollama models are interchangeable through configuration.

## Limitations and next steps

- Sample data is small and fictional; a real setup needs ingestion of public sources (e.g. central bank press releases) and document metadata such as dates.
- Human-in-the-loop approval via LangGraph interrupts before an analysis is released.
- Tracing and cost monitoring (e.g. Langfuse) for every agent step.
- Agent-to-agent communication across services (A2A) instead of a single process.

## License

MIT
