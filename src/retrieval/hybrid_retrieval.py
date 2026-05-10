"""
Hybrid retrieval pipeline for OCR-based RAG.

Stage 1 — Candidate generation (parallel):
  a) Dense vector search  (sentence-transformers cosine, ChromaDB HNSW)
  b) BM25 keyword search  (rank_bm25 Okapi BM25, in-memory per-category index)

Stage 2 — Fusion:
  Reciprocal Rank Fusion (RRF, k=60) merges the two ranked lists without
  requiring score normalization. Chunks appearing in both lists get a
  significant score boost.

Stage 3 — Cross-encoder rerank:
  The top-N fused candidates are re-scored by
  cross-encoder/ms-marco-MiniLM-L-6-v2. This model sees the full
  (query, passage) pair and produces a fine-grained relevance score.

BM25 index is built lazily per category and cached in memory.
The cache is invalidated when ChromaDB collection count changes
(i.e. after a new document is ingested).
"""
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.config import collection_name
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

RRF_K = 60
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class HybridRetriever:
    """Dense + BM25 → RRF → cross-encoder rerank."""

    def __init__(
        self,
        vector_store: VectorStore,
        reranker_model: str = RERANKER_MODEL,
        n_dense: int = 12,
        n_bm25: int = 12,
    ):
        self._store = vector_store
        self._reranker_model = reranker_model
        self._n_dense = n_dense
        self._n_bm25 = n_bm25
        self._cross_encoder: CrossEncoder | None = None
        # cache: category -> (BM25Okapi, ids, texts, metadatas, chunk_count_at_build)
        self._bm25_cache: dict[str, tuple] = {}

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def search_in_document(
        self,
        query: str,
        file_path: str,
        category: str,
        n_results: int = 6,
    ) -> list[dict[str, Any]]:
        """Hybrid search scoped to a single document — dense + BM25 filtered by file_path → rerank."""
        n_cand = max(n_results * 2, 12)

        # Dense (ChromaDB where filter)
        dense = self._store.search_in_document(query, file_path, category, n_results=n_cand)
        for r in dense:
            r["retrieval_method"] = "dense"

        # BM25 — score whole category index, keep only chunks from this file
        bm25_all = self._bm25_search(query, [category], n_cand, doc_type_filter=None)
        bm25 = [r for r in bm25_all if r["metadata"].get("file_path") == file_path]

        fused = self._rrf_fuse(dense, bm25)
        return self._rerank(query, fused, top_k=n_results)

    def search(
        self,
        query: str,
        categories: list[str],
        n_results: int = 8,
        doc_type_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run the full hybrid pipeline and return reranked results."""

        # Stage 1a: dense
        dense = self._store.search(
            query,
            categories,
            n_results=self._n_dense,
            doc_type_filter=doc_type_filter,
        )
        for r in dense:
            r["retrieval_method"] = "dense"

        # Stage 1b: BM25
        bm25 = self._bm25_search(query, categories, self._n_bm25, doc_type_filter)

        # Stage 2: RRF
        fused = self._rrf_fuse(dense, bm25)

        # Stage 3: cross-encoder rerank
        reranked = self._rerank(query, fused, top_k=n_results)

        return reranked

    # ------------------------------------------------------------------
    # Stage 1b — BM25
    # ------------------------------------------------------------------

    def _bm25_search(
        self,
        query: str,
        categories: list[str],
        n: int,
        doc_type_filter: str | None,
    ) -> list[dict]:
        tokens = _tokenize(query)
        results: list[dict] = []

        for cat in categories:
            bm25, ids, texts, metadatas = self._get_bm25_index(cat)
            if bm25 is None or not texts:
                continue

            scores = bm25.get_scores(tokens)
            top_idx = np.argsort(scores)[::-1][:n]

            for idx in top_idx:
                if scores[idx] <= 0:
                    continue
                meta = metadatas[idx]
                if doc_type_filter and meta.get("doc_type") != doc_type_filter:
                    continue
                results.append({
                    "text": texts[idx],
                    "metadata": meta,
                    "score": float(scores[idx]),
                    "category": cat,
                    "retrieval_method": "bm25",
                })

        return results

    def _get_bm25_index(self, category: str) -> tuple:
        """Return (BM25Okapi, ids, texts, metadatas), rebuilding if stale.

        Indexes content chunks only — summary chunks are excluded so they
        cannot pollute keyword search results.
        """
        try:
            col = self._store._client.get_collection(collection_name(category))
            current_count = col.count()
        except Exception:
            return None, [], [], []

        if current_count == 0:
            return None, [], [], []

        cached = self._bm25_cache.get(category)
        if cached and cached[4] == current_count:
            return cached[0], cached[1], cached[2], cached[3]

        logger.info("Building BM25 index for '%s' (count=%d)", category, current_count)
        data = col.get(
            where={"chunk_type": "content"},
            include=["documents", "metadatas"],
        )
        ids = data["ids"]
        texts = data["documents"]
        metadatas = data["metadatas"]

        tokenized = [_tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized)
        # Cache key uses total collection count so we rebuild on any change
        # (including the addition of a summary chunk).
        self._bm25_cache[category] = (bm25, ids, texts, metadatas, current_count)
        return bm25, ids, texts, metadatas

    # ------------------------------------------------------------------
    # Stage 2 — RRF
    # ------------------------------------------------------------------

    def _rrf_fuse(self, dense: list[dict], bm25: list[dict]) -> list[dict]:
        all_chunks: dict[str, dict] = {}
        rrf_scores: dict[str, float] = {}

        def chunk_id(r: dict) -> str:
            m = r["metadata"]
            return (
                f"{m.get('file_path','')}|{m.get('page_number','')}|{r['text'][:80]}"
            )

        for rank, r in enumerate(dense):
            cid = chunk_id(r)
            all_chunks.setdefault(cid, r)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

        for rank, r in enumerate(bm25):
            cid = chunk_id(r)
            if cid not in all_chunks:
                all_chunks[cid] = r
            else:
                # chunk appeared in both — mark it
                all_chunks[cid]["retrieval_method"] = "hybrid"
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

        sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)
        fused = []
        for cid in sorted_ids:
            chunk = dict(all_chunks[cid])
            chunk["rrf_score"] = round(rrf_scores[cid], 5)
            fused.append(chunk)

        return fused

    # ------------------------------------------------------------------
    # Stage 3 — cross-encoder rerank
    # ------------------------------------------------------------------

    def _rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []

        ce = self._get_cross_encoder()
        pairs = [[query, c["text"]] for c in candidates]
        ce_scores = ce.predict(pairs, show_progress_bar=False)

        for c, s in zip(candidates, ce_scores):
            c["rerank_score"] = round(float(s), 4)
            c["score"] = round(float(s), 4)

        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_k]

    def _get_cross_encoder(self) -> CrossEncoder:
        if self._cross_encoder is None:
            logger.info("Loading cross-encoder: %s", self._reranker_model)
            self._cross_encoder = CrossEncoder(self._reranker_model)
        return self._cross_encoder


# ------------------------------------------------------------------
# Shared tokenizer (OCR-aware: keeps numbers and alphanumeric codes)
# ------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
