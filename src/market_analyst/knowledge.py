"""RAG knowledge base: chunks markdown documents, embeds them and stores them in Qdrant."""

import uuid
from pathlib import Path

from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from market_analyst.types import Evidence

_NAMESPACE = uuid.UUID("6f1c2a9e-1d0b-4c7e-9f4a-2b8e5d3c7a10")


def chunk_text(text: str, max_chars: int = 800) -> list[str]:
    """Split on paragraphs and pack them into chunks of at most `max_chars` characters."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > max_chars:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return chunks


class KnowledgeBase:
    def __init__(self, client: QdrantClient, embeddings: Embeddings, collection: str):
        self.client = client
        self.embeddings = embeddings
        self.collection = collection

    def ingest_directory(self, directory: Path) -> int:
        """Embed all markdown files in `directory`. Stable point ids make re-runs idempotent."""
        sources: list[str] = []
        texts: list[str] = []
        for path in sorted(directory.glob("*.md")):
            for index, chunk in enumerate(chunk_text(path.read_text(encoding="utf-8"))):
                sources.append(f"doc:{path.name}#{index}")
                texts.append(chunk)
        if not texts:
            return 0

        vectors = self.embeddings.embed_documents(texts)
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
            )
        points = [
            PointStruct(
                id=str(uuid.uuid5(_NAMESPACE, source)),
                vector=vector,
                payload={"source": source, "text": text},
            )
            for source, text, vector in zip(sources, texts, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points)
        return len(points)

    def search(self, query: str, k: int = 3) -> list[Evidence]:
        vector = self.embeddings.embed_query(query)
        result = self.client.query_points(self.collection, query=vector, limit=k)
        return [
            Evidence(source=point.payload["source"], text=point.payload["text"])
            for point in result.points
            if point.payload
        ]


def make_qdrant_client(url: str | None) -> QdrantClient:
    return QdrantClient(url=url) if url else QdrantClient(":memory:")
