"""Bank key figures (KPIs) loaded from a CSV file."""

import csv
from pathlib import Path

from market_analyst.types import KeyFigure


def load_key_figures(path: Path) -> dict[str, KeyFigure]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {
            row["name"]: KeyFigure(
                name=row["name"],
                value=float(row["value"]),
                unit=row["unit"],
                period=row["period"],
                description=row["description"],
            )
            for row in csv.DictReader(handle)
        }
