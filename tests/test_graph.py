from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.types import Command

from market_analyst.graph import build_graph, check_citations

GOOD_DRAFT = (
    "The policy rate fell to 2.75 percent [doc:rates.md#0], which may compress the "
    "net interest margin of 1.62 percent [kpi:net_interest_margin]."
)


async def test_happy_path_is_approved(stub_tools):
    llm = FakeListChatModel(
        responses=["policy rate cut\nnet interest margin outlook", GOOD_DRAFT, "APPROVED"]
    )
    state = await build_graph(llm, stub_tools).ainvoke({"question": "What does the cut mean?"})

    assert state["approved"] is True
    assert state["revisions"] == 0
    assert state["plan"] == ["policy rate cut", "net interest margin outlook"]
    assert stub_tools.queries == state["plan"]


async def test_draft_without_citations_is_revised(stub_tools):
    llm = FakeListChatModel(
        responses=["policy rate cut", "Margins will fall.", GOOD_DRAFT, "APPROVED"]
    )
    state = await build_graph(llm, stub_tools).ainvoke({"question": "What does the cut mean?"})

    assert state["approved"] is True
    assert state["revisions"] == 1
    assert state["draft"] == GOOD_DRAFT


async def test_revision_limit_stops_the_loop(stub_tools):
    llm = FakeListChatModel(responses=["plan", "no sources", "no sources", "no sources"])
    state = await build_graph(llm, stub_tools, max_revisions=1).ainvoke({"question": "Question?"})

    assert state["approved"] is False
    assert state["revisions"] == 2


async def test_human_review_interrupts_and_resumes(stub_tools):
    llm = FakeListChatModel(responses=["policy rate cut", GOOD_DRAFT, "APPROVED"])
    graph = build_graph(llm, stub_tools, human_review=True)
    config = {"configurable": {"thread_id": "t1"}}

    paused = await graph.ainvoke({"question": "What does the cut mean?"}, config)
    interrupt_value = paused["__interrupt__"][0].value
    assert interrupt_value["approved_by_reviewer"] is True
    assert interrupt_value["sources"] == ["doc:rates.md#0", "kpi:net_interest_margin"]
    assert (await graph.aget_state(config)).next == ("human_review",)

    final = await graph.ainvoke(Command(resume={"action": "approve", "reviewer": "JD"}), config)
    assert final["released"] is True
    assert final["review_log"][0]["reviewer"] == "JD"
    assert (await graph.aget_state(config)).next == ()


async def test_human_rejection_feeds_back_into_the_analyst(stub_tools):
    revised = GOOD_DRAFT + " Further cuts are expected [doc:rates.md#0]."
    llm = FakeListChatModel(
        responses=["policy rate cut", GOOD_DRAFT, "APPROVED", revised, "APPROVED"]
    )
    graph = build_graph(llm, stub_tools, human_review=True)
    config = {"configurable": {"thread_id": "t2"}}

    await graph.ainvoke({"question": "What does the cut mean?"}, config)
    paused = await graph.ainvoke(
        Command(resume={"action": "reject", "feedback": "Mention further cuts."}), config
    )

    assert paused["draft"] == revised
    assert paused["feedback"] == ""  # the automatic reviewer approved the revision
    assert paused["review_log"][0]["action"] == "reject"
    assert "__interrupt__" in paused  # waiting for the human again


def test_check_citations_flags_unknown_sources():
    evidence = [{"source": "doc:a.md#0", "text": "x"}]
    assert check_citations("Claim [doc:a.md#0].", evidence, {}) == ""
    assert "no citations" in check_citations("Claim.", evidence, {})
    assert "doc:b.md#1" in check_citations("Claim [doc:b.md#1].", evidence, {})
