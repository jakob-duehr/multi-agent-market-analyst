"""Offline stand-ins for an LLM and an embedding model, so the system runs without an API key.

`DemoChatModel` does not reason. It recognises which agent is calling it and assembles an
answer from the context it receives, following fixed templates. Everything around it
(retrieval, MCP tools, citation checks, human review, cost tracking) runs for real.
Use it for demos and smoke tests only, and label its output as such.
"""

import hashlib
import math
import re
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from market_analyst.graph import ANALYST_PROMPT, CITATION, PLANNER_PROMPT, REVIEWER_PROMPT

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "and", "for", "our", "does", "how", "what", "will", "with", "this", "that", "from",
    "are", "was", "has", "have", "can", "may", "its", "into", "over", "about", "which", "pose",
    "affect", "affects", "impact", "latest", "weaker", "risks", "risk",
}  # fmt: skip
_KPI_HINTS = {
    "margin": "net_interest_margin",
    "rate": "net_interest_margin",
    "income": "net_interest_income",
    "npl": "npl_ratio",
    "default": "npl_ratio",
    "estate": "cre_exposure_share",
    "property": "cre_exposure_share",
    "loan": "loan_growth_yoy",
    "lending": "loan_growth_yoy",
    "capital": "cet1_ratio",
    "cet1": "cet1_ratio",
}
_LABELS = {"npl": "NPL", "cre": "CRE", "cet1": "CET1", "yoy": "year on year"}
_EVIDENCE_LINE = re.compile(r"^\[(doc:[^\]]+)\] ?(.*)$")
_KPI_LINE = re.compile(r"^\[kpi:([^\]]+)\] (.+): ([\d.]+) (\S+(?: \S+)?) \((.+)\)$")


def keywords(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOPWORDS}


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class HashingEmbeddings(Embeddings):
    """Bag-of-words vectors via feature hashing. Deterministic, offline, keyword-based."""

    def __init__(self, size: int = 512):
        self.size = size

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for word in keywords(text):
            index = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size
            vector[index] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _parse_context(text: str) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    evidence: list[tuple[str, str]] = []
    figures: list[dict[str, str]] = []
    for line in text.splitlines():
        if match := _KPI_LINE.match(line.strip()):
            name, description, value, unit, period = match.groups()
            figures.append(
                {"name": name, "desc": description, "value": value, "unit": unit, "period": period}
            )
        elif match := _EVIDENCE_LINE.match(line.strip()):
            evidence.append((match.group(1), match.group(2)))
        elif evidence and line.strip() and not line.startswith(("Key figures", "Question")):
            source, body = evidence[-1]
            evidence[-1] = (source, f"{body} {line.strip()}")
    return evidence, figures


def _best_sentence(text: str, words: set[str]) -> str:
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text)
        if s.strip() and not s.startswith("#") and "invented for demonstration" not in s
    ]
    return max(sentences, key=lambda s: len(keywords(s) & words), default="")


class DemoChatModel(BaseChatModel):
    """Scripted offline model. See module docstring."""

    @property
    def _llm_type(self) -> str:
        return "demo"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        system = str(messages[0].content) if messages else ""
        prompt = "\n".join(str(m.content) for m in messages)
        if system == PLANNER_PROMPT:
            content = self._plan(str(messages[-1].content))
        elif system == ANALYST_PROMPT:
            content = self._analyse(prompt)
        elif system == REVIEWER_PROMPT:
            content = self._review(prompt)
        else:
            content = "OK"
        message = AIMessage(
            content=content,
            usage_metadata={
                "input_tokens": estimate_tokens(prompt),
                "output_tokens": estimate_tokens(content),
                "total_tokens": estimate_tokens(prompt) + estimate_tokens(content),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    @staticmethod
    def _plan(question: str) -> str:
        words = [w for w in _WORD.findall(question.lower()) if len(w) > 2 and w not in _STOPWORDS]
        topic = " ".join(words) or question
        return f"{topic}\n{topic} outlook for banks"

    @staticmethod
    def _analyse(prompt: str) -> str:
        question = next(
            (
                line[len("Question: ") :]
                for line in prompt.splitlines()
                if line.startswith("Question: ")
            ),
            "",
        )
        words = keywords(question)
        evidence, figures = _parse_context(prompt)
        ranked = sorted(evidence, key=lambda item: len(keywords(item[1]) & words), reverse=True)

        sentences = []
        for source, text in ranked[:2]:
            if sentence := _best_sentence(text, words):
                sentences.append(f"{sentence.rstrip('.')} [{source}].")

        wanted = {_KPI_HINTS[w] for w in words if w in _KPI_HINTS} or {"net_interest_margin"}
        for figure in [f for f in figures if f["name"] in wanted][:2]:
            label = " ".join(_LABELS.get(part, part) for part in figure["name"].split("_"))
            value = figure["value"].removesuffix(".0")
            sentences.append(
                f"For Example Bank AG, the {label} currently stands at {value} "
                f"{figure['unit']} ({figure['period']}) [kpi:{figure['name']}]."
            )

        if ranked:
            sentences.append(
                "The evidence indicates the direction of the effect but does not allow a precise "
                f"quantification, so this figure should be monitored closely [{ranked[0][0]}]."
            )
        return " ".join(sentences) or "The provided evidence is insufficient to answer."

    @staticmethod
    def _review(prompt: str) -> str:
        analysis = prompt.split("Analysis to review:", 1)[-1]
        return "APPROVED" if CITATION.search(analysis) else "- The analysis cites no sources."
