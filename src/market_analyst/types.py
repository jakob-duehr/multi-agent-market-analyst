"""Shared data types."""

from typing import TypedDict


class Evidence(TypedDict):
    """A piece of retrieved context. `source` is the citation id the agents must use."""

    source: str
    text: str


class KeyFigure(TypedDict):
    name: str
    value: float
    unit: str
    period: str
    description: str
