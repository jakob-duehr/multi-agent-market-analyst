from fastapi.testclient import TestClient

from market_analyst.api import create_app


class StubGraph:
    async def ainvoke(self, state):
        return {
            "question": state["question"],
            "plan": ["policy rate"],
            "draft": "Margins may fall [doc:rates.md#0] [kpi:net_interest_margin].",
            "approved": True,
            "revisions": 0,
        }


def test_health():
    with TestClient(create_app(graph=StubGraph())) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_analyze_returns_sources():
    with TestClient(create_app(graph=StubGraph())) as client:
        response = client.post("/analyze", json={"question": "What does the rate cut mean?"})
    assert response.status_code == 200
    body = response.json()
    assert body["approved"] is True
    assert body["sources"] == ["doc:rates.md#0", "kpi:net_interest_margin"]


def test_analyze_validates_input():
    with TestClient(create_app(graph=StubGraph())) as client:
        assert client.post("/analyze", json={"question": "?"}).status_code == 422
