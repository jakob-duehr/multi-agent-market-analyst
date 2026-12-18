from pathlib import Path

from market_analyst.knowledge import chunk_text

DOCUMENTS = Path(__file__).resolve().parents[1] / "data" / "documents"


def test_chunk_text_respects_max_size():
    text = "\n\n".join(["a" * 300] * 5)
    chunks = chunk_text(text, max_chars=800)
    assert len(chunks) == 3
    assert all(len(chunk) <= 800 for chunk in chunks)


def test_ingest_and_search(knowledge):
    hits = knowledge.search("policy rate cut", k=2)
    assert len(hits) == 2
    assert all(hit["source"].startswith("doc:") for hit in hits)
    assert all(hit["text"] for hit in hits)


def test_ingest_is_idempotent(knowledge):
    before = knowledge.client.count(knowledge.collection).count
    knowledge.ingest_directory(DOCUMENTS)
    assert knowledge.client.count(knowledge.collection).count == before


def test_key_figures(figures):
    assert figures["cet1_ratio"]["value"] == 14.2
    assert figures["cet1_ratio"]["unit"] == "%"
