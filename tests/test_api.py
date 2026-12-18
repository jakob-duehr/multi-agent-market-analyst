from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver

from market_analyst.api import create_app
from market_analyst.graph import build_graph

DRAFT = "Margins may fall [doc:rates.md#0] [kpi:net_interest_margin]."
REVISED = "Margins may fall slightly [doc:rates.md#0] [kpi:net_interest_margin]."


def make_client(stub_tools, responses) -> TestClient:
    llm = FakeListChatModel(responses=responses)
    graph = build_graph(llm, stub_tools, human_review=True)
    return TestClient(create_app(graph=graph))


def start(client: TestClient) -> dict:
    response = client.post("/analyses", json={"question": "What does the rate cut mean?"})
    assert response.status_code == 201
    return response.json()


def test_health(stub_tools):
    with make_client(stub_tools, ["x"]) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_analysis_waits_for_human_review(stub_tools):
    with make_client(stub_tools, ["policy rate", DRAFT, "APPROVED"]) as client:
        body = start(client)
        assert body["status"] == "pending_review"
        assert body["approved_by_reviewer"] is True
        assert body["sources"] == ["doc:rates.md#0", "kpi:net_interest_margin"]
        assert body["usage"]["llm_calls"] == 3
        assert body["budget_exceeded"] is False
        assert client.get(f"/analyses/{body['id']}").json()["status"] == "pending_review"


def test_approve_releases_the_analysis(stub_tools):
    with make_client(stub_tools, ["policy rate", DRAFT, "APPROVED"]) as client:
        analysis_id = start(client)["id"]
        decision = {"action": "approve", "reviewer": "J. Dühr"}
        body = client.post(f"/analyses/{analysis_id}/decision", json=decision).json()

        assert body["status"] == "released"
        assert body["analysis"] == DRAFT
        assert body["review_log"][0]["action"] == "approve"
        assert body["review_log"][0]["reviewer"] == "J. Dühr"


def test_edit_releases_the_corrected_text(stub_tools):
    with make_client(stub_tools, ["policy rate", DRAFT, "APPROVED"]) as client:
        analysis_id = start(client)["id"]
        decision = {"action": "edit", "text": REVISED}
        body = client.post(f"/analyses/{analysis_id}/decision", json=decision).json()

        assert body["status"] == "released"
        assert body["analysis"] == REVISED
        assert body["review_log"][0]["original_draft"] == DRAFT


def test_reject_sends_the_draft_back_to_the_analyst(stub_tools):
    responses = ["policy rate", DRAFT, "APPROVED", REVISED, "APPROVED"]
    with make_client(stub_tools, responses) as client:
        analysis_id = start(client)["id"]
        decision = {"action": "reject", "feedback": "Mention the expected further cuts."}
        body = client.post(f"/analyses/{analysis_id}/decision", json=decision).json()

        assert body["status"] == "pending_review"
        assert body["analysis"] == REVISED
        assert body["review_log"][0]["feedback"] == "Mention the expected further cuts."


def test_decision_validation_and_conflicts(stub_tools):
    with make_client(stub_tools, ["policy rate", DRAFT, "APPROVED"]) as client:
        analysis_id = start(client)["id"]
        url = f"/analyses/{analysis_id}/decision"
        assert client.post(url, json={"action": "reject"}).status_code == 422
        assert client.post(url, json={"action": "edit"}).status_code == 422
        assert client.post(url, json={"action": "approve"}).status_code == 200
        assert client.post(url, json={"action": "approve"}).status_code == 409
        assert client.get("/analyses/unknown-id").status_code == 404


def test_without_human_review_the_analysis_completes(stub_tools):
    # Without human review the API still needs a checkpointer to read results back by id.
    llm = FakeListChatModel(responses=["policy rate", DRAFT, "APPROVED"])
    graph = build_graph(llm, stub_tools, checkpointer=InMemorySaver())
    with TestClient(create_app(graph=graph)) as client:
        body = start(client)
        assert body["status"] == "completed"
        assert body["analysis"] == DRAFT


def test_question_is_validated(stub_tools):
    with make_client(stub_tools, ["x"]) as client:
        assert client.post("/analyses", json={"question": "?"}).status_code == 422
