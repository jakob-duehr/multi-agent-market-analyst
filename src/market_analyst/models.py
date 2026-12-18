"""Factories for chat models and embeddings, so providers can be swapped via configuration."""

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel

from market_analyst.config import Settings


def make_chat_model(settings: Settings) -> BaseChatModel:
    if settings.llm_provider == "demo":
        from market_analyst.offline import DemoChatModel

        return DemoChatModel()
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.chat_model, base_url=settings.ollama_base_url, temperature=0
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=settings.chat_model, temperature=0)


def make_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "fake":
        # Random but deterministic vectors: no API calls, only for tests.
        return DeterministicFakeEmbedding(size=256)
    if settings.embedding_provider == "hashing":
        # Keyword-based vectors: offline, good enough for demos on small document sets.
        from market_analyst.offline import HashingEmbeddings

        return HashingEmbeddings()
    if settings.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=settings.embedding_model)
