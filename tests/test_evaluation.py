from market_analyst.evaluation import citation_validity, keyword_coverage, retrieval_recall, score


def test_retrieval_recall_matches_by_prefix():
    assert retrieval_recall(["doc:a.md"], ["doc:a.md#0", "doc:b.md#1"]) == 1.0
    assert retrieval_recall(["doc:a.md", "doc:c.md"], ["doc:a.md#0"]) == 0.5


def test_citation_validity():
    assert citation_validity("x [doc:a.md#0] y [doc:z.md#0]", {"doc:a.md#0"}) == 0.5
    assert citation_validity("no citations", {"doc:a.md#0"}) == 0.0


def test_keyword_coverage_is_case_insensitive():
    assert keyword_coverage("The NPL ratio rises", ["npl", "refinancing"]) == 0.5


def test_score_combines_metrics():
    state = {
        "evidence": [{"source": "doc:a.md#0", "text": "t"}],
        "figures": {"cet1_ratio": {}},
        "draft": "CET1 stays stable [kpi:cet1_ratio].",
        "approved": True,
    }
    case = {"expected_sources": ["doc:a.md"], "keywords": ["CET1"]}
    assert score(case, state) == {
        "retrieval_recall": 1.0,
        "citation_validity": 1.0,
        "keyword_coverage": 1.0,
        "approved": 1.0,
        "tokens": 0.0,
        "cost_usd": 0.0,
    }
