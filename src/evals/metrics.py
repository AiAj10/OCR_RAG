"""
Information-retrieval metrics for the search-on-document pipeline.

A retrieved chunk is *relevant* iff:
  (a) it comes from the same source_file as the golden item, AND
  (b) any of the golden `supporting_substrings` appears in the chunk text
      (case-insensitive, whitespace-collapsed) — OR the chunk's
      `page_number` is in `supporting_pages` when no substring is given.

This avoids relying on UUID chunk IDs (which change on re-ingest) and
instead grounds relevance in document content.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

from src.evals.dataset import GoldenItem


# ------------------------------------------------------------------
# Relevance judgement
# ------------------------------------------------------------------

_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).lower().strip()


def chunk_is_relevant(chunk: dict, golden: GoldenItem) -> bool:
    """Return True if `chunk` should count as relevant for `golden`."""
    meta = chunk.get("metadata", {})
    if meta.get("source_file") != golden.source_file:
        return False

    text_norm = _norm(chunk.get("text", ""))
    if golden.supporting_substrings:
        for sub in golden.supporting_substrings:
            if _norm(sub) and _norm(sub) in text_norm:
                return True
        return False

    # Fall back to page-based matching when no substring was given
    page = meta.get("page_number")
    return page in golden.supporting_pages


def relevance_vector(retrieved: list[dict], golden: GoldenItem) -> list[int]:
    """Binary 0/1 relevance for each retrieved chunk, in rank order."""
    return [1 if chunk_is_relevant(c, golden) else 0 for c in retrieved]


# ------------------------------------------------------------------
# Metrics @ k
# ------------------------------------------------------------------

def hit_at_k(rels: list[int], k: int) -> float:
    """1.0 if any of top-k is relevant, else 0.0."""
    return 1.0 if any(rels[:k]) else 0.0


def precision_at_k(rels: list[int], k: int) -> float:
    if k == 0:
        return 0.0
    return sum(rels[:k]) / k


def recall_at_k(rels: list[int], k: int, total_relevant: int) -> float:
    if total_relevant == 0:
        # Convention: if there are no relevant chunks in the corpus, recall
        # is undefined — return 0.0 and let the caller decide whether to
        # exclude the item from the average.
        return 0.0
    return sum(rels[:k]) / total_relevant


def ndcg_at_k(rels: list[int], k: int, total_relevant: int) -> float:
    """Standard binary-relevance nDCG@k.

    DCG = sum_{i=1..k} rel_i / log2(i + 1)
    IDCG = the same with the optimal ranking (all relevant first), capped
           at min(k, total_relevant). When `total_relevant` is 0 we return
           0.0 to keep the metric defined.
    """
    if total_relevant == 0 or k == 0:
        return 0.0
    dcg = 0.0
    for i, r in enumerate(rels[:k], start=1):
        if r:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(k, total_relevant)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ------------------------------------------------------------------
# Aggregation
# ------------------------------------------------------------------

@dataclass
class PerItemScores:
    item_id: str
    question: str
    rels: list[int]
    total_relevant: int
    scores: dict[str, float]   # e.g. {"hit@1": 1.0, "ndcg@5": 0.91, ...}


def score_item(
    retrieved: list[dict],
    golden: GoldenItem,
    total_relevant_in_doc: int,
    ks: Iterable[int] = (1, 3, 5, 10),
) -> PerItemScores:
    rels = relevance_vector(retrieved, golden)
    out: dict[str, float] = {}
    for k in ks:
        out[f"hit@{k}"]       = hit_at_k(rels, k)
        out[f"precision@{k}"] = precision_at_k(rels, k)
        out[f"recall@{k}"]    = recall_at_k(rels, k, total_relevant_in_doc)
        out[f"ndcg@{k}"]      = ndcg_at_k(rels, k, total_relevant_in_doc)
    return PerItemScores(
        item_id=golden.id,
        question=golden.question,
        rels=rels,
        total_relevant=total_relevant_in_doc,
        scores=out,
    )


def aggregate(per_item: list[PerItemScores]) -> dict[str, float]:
    """Macro-average each metric across items."""
    if not per_item:
        return {}
    keys = per_item[0].scores.keys()
    return {
        k: round(sum(p.scores[k] for p in per_item) / len(per_item), 4)
        for k in keys
    }
