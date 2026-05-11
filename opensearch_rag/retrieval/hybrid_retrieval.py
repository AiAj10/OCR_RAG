"""
Hybrid retrieval for OpenSearch.

Stage 1 — parallel candidate generation:
  a) Dense k-NN  via OpenSearch knn query  (Bedrock Cohere embeddings)
  b) BM25 keyword via OpenSearch match query

Stage 2 — Reciprocal Rank Fusion (RRF, k=60)
  Merges the two ranked lists in Python without score normalisation.
  Chunks that appear in both lists receive a double RRF contribution.

Stage 3 — Cross-encoder rerank (local)
  cross-encoder/ms-marco-MiniLM-L-6-v2 rescores the top-N fused
  candidates with full (query, passage) pairs.

This mirrors src/retrieval/hybrid_retrieval.py exactly in behaviour,
swapping ChromaDB + in-memory BM25 for OpenSearch queries.
"""
from __future__ import annotations

import logging
from typing import Any

from sentence_transformers import CrossEncoder

from opensearch_rag.config import N_BM25, N_DENSE, RERANKER_MODEL, RRF_K
from opensearch_rag.retrieval.opensearch_store import OpenSearchStore

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Dense + BM25 (OpenSearch) → RRF → cross-encoder rerank."""

    def __init__(
        self,
        store: OpenSearchStore,
        reranker_model: str = RERANKER_MODEL,
        n_dense: int = N_DENSE,
        n_bm25: int = N_BM25,
    ):
        self._store = store
        self._reranker_model = reranker_model
        self._n_dense = n_dense
        self._n_bm25 = n_bm25
        self._cross_encoder: CrossEncoder | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def search_in_document(
        self,
        query: str,
        file_path: str,
        category: str,
        n_results: int = 6,
    ) -> list[dict[str, Any]]:
        """Hybrid search scoped to a single document."""
        n_cand = max(n_results * 2, 12)

        dense = self._store.dense_search(
            query, category, n_results=n_cand, file_path=file_path
        )
        bm25 = self._store.bm25_search(
            query, category, n_results=n_cand, file_path=file_path
        )

        fused = self._rrf_fuse(dense, bm25)
        return self._rerank(query, fused, top_k=n_results)

    def search(
        self,
        query: str,
        categories: list[str],
        n_results: int = 8,
        doc_type_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Cross-category hybrid search."""
        dense_all: list[dict] = []
        bm25_all: list[dict] = []

        for cat in categories:
            dense_all.extend(
                self._store.dense_search(
                    query, cat,
                    n_results=self._n_dense,
                    doc_type_filter=doc_type_filter,
                )
            )
            bm25_all.extend(
                self._store.bm25_search(
                    query, cat,
                    n_results=self._n_bm25,
                    doc_type_filter=doc_type_filter,
                )
            )

        # Sort each list by score before RRF so rank order is meaningful
        dense_all.sort(key=lambda x: x["score"], reverse=True)
        bm25_all.sort(key=lambda x: x["score"], reverse=True)

        fused = self._rrf_fuse(dense_all, bm25_all)
        return self._rerank(query, fused, top_k=n_results)

    # ------------------------------------------------------------------
    # Stage 2 — RRF fusion
    # ------------------------------------------------------------------

    def _rrf_fuse(self, dense: list[dict], bm25: list[dict]) -> list[dict]:
        all_chunks: dict[str, dict] = {}
        rrf_scores: dict[str, float] = {}

        def chunk_key(r: dict) -> str:
            m = r["metadata"]
            return (
                f"{m.get('file_path', '')}|{m.get('page_number', '')}|{r['text'][:80]}"
            )

        for rank, r in enumerate(dense):
            cid = chunk_key(r)
            all_chunks.setdefault(cid, r)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)

        for rank, r in enumerate(bm25):
            cid = chunk_key(r)
            if cid not in all_chunks:
                all_chunks[cid] = r
            else:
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
