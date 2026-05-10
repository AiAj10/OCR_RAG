"""
Golden dataset schema and JSON I/O.

A golden item is one (question, ground-truth) tuple used to score retrieval.
We store *substrings* of the answer rather than chunk IDs because chunk IDs
are UUIDs that change every time a document is re-indexed — substrings are
stable across re-ingest.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.config import BASE_DIR

GOLDEN_DIR = BASE_DIR / "evals" / "golden"
RESULTS_DIR = BASE_DIR / "evals" / "results"


@dataclass
class GoldenItem:
    id: str
    category: str
    source_file: str       # PDF filename, not absolute path
    file_path: str         # absolute path used by the retriever
    question: str
    expected_answer: str
    supporting_pages: list[int]
    supporting_substrings: list[str] = field(default_factory=list)
    difficulty: str = "medium"   # easy | medium | hard
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GoldenItem":
        return cls(**d)


def golden_path(category: str) -> Path:
    return GOLDEN_DIR / f"{category}.json"


def save_golden(category: str, items: list[GoldenItem]) -> Path:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    path = golden_path(category)
    payload = {
        "category": category,
        "count": len(items),
        "items": [i.to_dict() for i in items],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return path


def load_golden(category: str) -> list[GoldenItem]:
    path = golden_path(category)
    if not path.exists():
        raise FileNotFoundError(
            f"No golden dataset for '{category}'. "
            f"Run: python -m src.evals.generate_golden --category {category}"
        )
    payload = json.loads(path.read_text())
    return [GoldenItem.from_dict(d) for d in payload["items"]]
