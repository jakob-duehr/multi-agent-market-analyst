# Multi-Agent Market Analyst

A multi-agent LLM system that reads market news and estimates how they may affect a bank's key figures. Built with **LangGraph**, **RAG** on **Qdrant**, an **MCP** tool server and a **FastAPI** service.

Example question: *"What risks does the commercial real estate market pose for our NPL ratio?"*
The agents plan the research, retrieve evidence through MCP tools, write an analysis in which every claim cites its source, and a reviewer agent rejects drafts with missing or invented citations. Before an analysis is released, a person approves, edits or rejects it (human-in-the-loop, four-eyes principle).

> The sample documents and key figures in `data/` are **fictional** ("Exampleland", "Example Bank AG"). Replace them with your own public sources.

![Offline demo run: analysis waits for human review, then gets released](docs/demo.png)

*Offline demo run (`uv run market-analyst-demo`). The analysis text comes from a scripted demo model, not from an LLM; retrieval, the MCP server, the citation check, human review and cost tracking are real. See [Try it without an API key](#try-it-without-an-api-key).*

## Architecture

```mermaid
flowchart LR
    U[Client] -->|POST /analyses| API[FastAPI]
    API --> G

    subgraph G[LangGraph workflow]
        P[Planner<br/>LLM] --> R[Researcher<br/>tools only]
        R --> A[Analyst<br/>LLM]
        A --> V{Reviewer<br/>citation check + LLM}
        V -->|revise| A
        V -->|approved or limit reached| H{Human review<br/>interrupt}
        H -->|reject with feedback| A
    end

    R -->|MCP over stdio| M[MCP server]
    M --> Q[(Qdrant<br/>vector store)]
    M --> K[(Key figures<br/>CSV)]
    H -->|approve or edit| OUT[Released analysis]
    CP[(Checkpointer)] -.stores paused runs.- G
```

| Step | Role | Uses an LLM |
| --- | --- | --- |
| Planner | Splits the question into up to four focused search queries | yes |
| Researcher | Calls `search_documents` and `get_key_figures` for each query | no |
| Analyst | Writes the analysis; every claim must cite `[doc:...]` or `[kpi:...]` | yes |
| Reviewer | Guardrail: rule-based citation check, then an LLM review; sends the draft back up to `MAA_MAX_REVISIONS` times | yes |
| Human review | Pauses the run until a person approves, edits or rejects the draft | no |

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # add your OPENAI_API_KEY, or switch to Ollama
uv sync
uv run uvicorn market_analyst.api:app --reload
```

```bash
curl -X POST localhost:8000/analyses \
  -H "Content-Type: application/json" \
  -d '{"question": "How does the latest rate cut affect our net interest margin?"}'
```

The response contains an `id`, the status `pending_review`, the draft, the cited sources, the research plan, the number of automatic revisions, whether the reviewer agent approved the draft, and the token usage and cost of the run.

## Human-in-the-loop

No analysis leaves the system without a person's decision. After the reviewer agent is done, the graph pauses with a LangGraph `interrupt`. A checkpointer stores the paused run, so the decision can come minutes or hours later without re-running (and re-paying for) the LLM steps.

```bash
# approve as is
curl -X POST localhost:8000/analyses/<id>/decision -H "Content-Type: application/json" \
  -d '{"action": "approve", "reviewer": "Jane Doe"}'

# correct the text yourself and release it
curl -X POST localhost:8000/analyses/<id>/decision -H "Content-Type: application/json" \
  -d '{"action": "edit", "text": "Corrected analysis ...", "reviewer": "Jane Doe"}'

# send it back to the analyst agent with feedback (it returns to pending_review afterwards)
curl -X POST localhost:8000/analyses/<id>/decision -H "Content-Type: application/json" \
  -d '{"action": "reject", "feedback": "Quantify the effect on the NPL ratio.", "reviewer": "Jane Doe"}'
```

| Status | Meaning |
| --- | --- |
| `pending_review` | Waiting for a human decision |
| `released` | Approved or edited by a person |
| `completed` | Finished without human review (`MAA_HUMAN_REVIEW=false`) |

Every decision is written to a `review_log` with reviewer, timestamp, feedback and, for edits, the original draft, so it is traceable who released what. Only drafts that passed the automatic citation check reach a person, which keeps review time low.

**With Docker** (API plus a Qdrant server):

```bash
docker compose up --build
```

**Local models instead of OpenAI:** set `MAA_LLM_PROVIDER=ollama` and `MAA_EMBEDDING_PROVIDER=ollama` in `.env` (see `.env.example`).

## Try it without an API key

```bash
uv sync
uv run market-analyst-demo                      # one analysis through the API, MCP server and human review
uv run market-analyst-demo "Will weaker SME loan demand affect our net interest income?"
uv run market-analyst-demo --svg docs/demo.svg  # save the output as a screenshot
```

The demo uses two offline stand-ins:

- `MAA_LLM_PROVIDER=demo`: a scripted model (`DemoChatModel`) that recognises which agent is calling and assembles the answer from the retrieved sources using fixed templates. It does not reason and is meant for demos and smoke tests only.
- `MAA_EMBEDDING_PROVIDER=hashing`: keyword-based vectors via feature hashing, good enough for retrieval on the small sample set.

Everything else is the real system: the FastAPI endpoints, the MCP server started over stdio, Qdrant retrieval, the citation guardrail, the human review interrupt and the cost tracking (token counts are estimated in demo mode). The same settings also work for the API server, e.g. `MAA_LLM_PROVIDER=demo MAA_EMBEDDING_PROVIDER=hashing uv run uvicorn market_analyst.api:app`.

## Cost control

Every LLM call records its token usage (from LangChain's `usage_metadata`). Each analysis reports the totals, the cost and a breakdown per agent:

```json
"usage": {
  "llm_calls": 3,
  "input_tokens": 2350,
  "output_tokens": 445,
  "cost_usd": 0.000620,
  "by_step": {
    "planner":  {"calls": 1, "input_tokens": 150,  "output_tokens": 40},
    "analyst":  {"calls": 1, "input_tokens": 900,  "output_tokens": 400},
    "reviewer": {"calls": 1, "input_tokens": 1300, "output_tokens": 5}
  }
},
"budget_exceeded": false
```

- **Prices** are configured per 1M tokens (`MAA_INPUT_PRICE_PER_MTOK`, `MAA_OUTPUT_PRICE_PER_MTOK`). The defaults match gpt-4o-mini; adjust them when you switch models. Local Ollama models cost nothing per token.
- **Budget per analysis** (`MAA_MAX_COST_PER_ANALYSIS_USD`, default $0.05): once an analysis has cost this much, the reviewer stops requesting automatic revisions and the current draft goes to human review with `budget_exceeded: true`. This prevents runaway revision loops.
- **Evaluation** reports tokens and cost per question and the total cost of the run.

With the sample data, one analysis with gpt-4o-mini uses roughly 2,400 input and 500 output tokens, which is well below one US cent. Real document sets increase the evidence passed to the analyst and reviewer.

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
- **Human review after the automatic review.** People only see drafts whose citations are valid. Paused runs live in a checkpointer, so resuming does not repeat earlier LLM calls.
- **Cost as a first-class signal.** Usage is recorded per agent step inside the graph state, so it survives pauses and human rejections, and a budget can stop the revision loop.

## Limitations and next steps

- Sample data is small and fictional; a real setup needs ingestion of public sources (e.g. central bank press releases) and document metadata such as dates.
- Paused runs are stored in memory and are lost on restart; production needs a persistent checkpointer (e.g. Postgres) and authentication for reviewers.
- Tracing of prompts and responses (e.g. Langfuse or OpenTelemetry) in addition to the built-in token and cost tracking.
- A model per agent. Today planner, analyst and reviewer share one chat model (`MAA_CHAT_MODEL`). Configuring them separately, e.g. a small, cheap model for planning and review and a stronger one for the analysis, is a common cost/quality trade-off; the per-step cost tracking would show its effect directly.

### Future work: exposing the analyst via A2A

Inside the service, LangGraph orchestrates the agents and MCP connects them to data. Making the whole analyst available to other teams' agents would add the [Agent2Agent (A2A) protocol](https://a2a-protocol.org/) at the outer boundary:

```
other agents --A2A--> market analyst (LangGraph inside) --MCP--> data and tools
```

- **Agent Card** describing one skill: "analyse market developments and their impact on key figures".
- **Human review maps to the A2A task lifecycle.** The graph's `interrupt` becomes `TASK_STATE_INPUT_REQUIRED`, with the draft, sources and allowed actions in the status message. The task resumes on a follow-up message with the same `taskId` and `contextId`, and ends as `TASK_STATE_COMPLETED` with the released analysis as an artifact. A rejection moves it back to `TASK_STATE_WORKING`.

| LangGraph | REST API | A2A |
| --- | --- | --- |
| `thread_id` | analysis `id` | `taskId` / `contextId` |
| `interrupt(...)` | `pending_review` | `TASK_STATE_INPUT_REQUIRED` |
| `Command(resume=...)` | `POST /analyses/{id}/decision` | follow-up message with the same `taskId` |
| `released` | `released` | `TASK_STATE_COMPLETED` + artifact |
| checkpointer | – | task store |

- **Four-eyes principle:** the requesting agent must not approve its own request. Decisions come from authorised reviewers through the review API; the requesting agent follows the task via push notifications or polling. Unauthorised answers lead to `TASK_STATE_AUTH_REQUIRED` or are rejected.
- **Robustness:** validate decisions (a rejection needs feedback), reject follow-ups with a mismatching `contextId`, cancel tasks that wait too long, and use a persistent task store.

A2A is deliberately not used between the agents inside this service: they run in one process, and a protocol boundary there would only add latency and complexity.

## License

MIT
