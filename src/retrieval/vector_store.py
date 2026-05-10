"""
ChromaDB vector store — one collection per category.

Design rationale:
  - Isolation: access control is enforced at collection level
  - Independence: each category can grow, be cleared, or be re-indexed
    without touching other categories
  - Simplicity: 25 ChromaDB collections is trivial overhead
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from src.config import CHROMA_DIR, EMBEDDING_MODEL, collection_name
from src.ingestion.chunker import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStore:
    """Thin wrapper around ChromaDB with per-category collections."""

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        self._persist_dir = persist_dir
        self._persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=str(self._persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )

        logger.info("Loading embedding model: %s", embedding_model)
        self._embedder = SentenceTransformer(embedding_model)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[DocumentChunk], category: str) -> int:
        """Embed and store chunks in the category collection. Returns count added."""
        if not chunks:
            return 0

        col = self._get_or_create_collection(category)
        texts = [c.text for c in chunks]
        embeddings = self._embed(texts)

        col.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=texts,
            metadatas=[c.metadata for c in chunks],
        )
        logger.info("Stored %d chunks in collection '%s'", len(chunks), collection_name(category))
        return len(chunks)

    def document_already_indexed(self, file_path: str, category: str) -> bool:
        """Check whether the document has at least one content chunk indexed."""
        try:
            col = self._client.get_collection(collection_name(category))
            results = col.get(
                where={"$and": [
                    {"file_path":  file_path},
                    {"chunk_type": "content"},
                ]},
                limit=1,
            )
            return len(results["ids"]) > 0
        except Exception:
            return False

    def delete_document(self, file_path: str, category: str) -> int:
        """Remove all chunks for a given source file. Returns count removed."""
        try:
            col = self._client.get_collection(collection_name(category))
            results = col.get(where={"file_path": file_path})
            ids = results["ids"]
            if ids:
                col.delete(ids=ids)
            return len(ids)
        except Exception:
            return 0

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        categories: list[str],
        n_results: int = 5,
        doc_type_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search across allowed categories and return merged, ranked results.

        Args:
            query: Natural language query
            categories: List of category names the user is allowed to access
            n_results: Total results to return (distributed across categories)
            doc_type_filter: Optional filter e.g. "lease", "report"
        """
        if not categories:
            return []

        query_embedding = self._embed([query])[0]
        per_cat = max(2, n_results // len(categories))

        all_results: list[dict] = []
        for cat in categories:
            try:
                col = self._client.get_collection(collection_name(cat))
            except Exception:
                continue  # collection doesn't exist yet

            # Always exclude summary chunks from RAG retrieval
            if doc_type_filter:
                where = {"$and": [
                    {"chunk_type": "content"},
                    {"doc_type": doc_type_filter},
                ]}
            else:
                where = {"chunk_type": "content"}
            try:
                res = col.query(
                    query_embeddings=[query_embedding],
                    n_results=min(per_cat, col.count()),
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as e:
                logger.warning("Search failed in '%s': %s", cat, e)
                continue

            for doc, meta, dist in zip(
                res["documents"][0], res["metadatas"][0], res["distances"][0]
            ):
                all_results.append({
                    "text": doc,
                    "metadata": meta,
                    "score": 1 - dist,  # cosine similarity
                    "category": cat,
                })

        # Sort by score descending and cap
        all_results.sort(key=lambda x: x["score"], reverse=True)
        return all_results[:n_results]

    def search_in_document(
        self,
        query: str,
        file_path: str,
        category: str,
        n_results: int = 6,
    ) -> list[dict[str, Any]]:
        """Dense search scoped to a single source file."""
        try:
            col = self._client.get_collection(collection_name(category))
            count = col.count()
            if count == 0:
                return []
        except Exception:
            return []

        query_embedding = self._embed([query])[0]
        try:
            res = col.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, count),
                where={"$and": [
                    {"file_path": file_path},
                    {"chunk_type": "content"},   # exclude summary chunk
                ]},
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.warning("search_in_document failed: %s", e)
            return []

        results = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            results.append({
                "text": doc,
                "metadata": meta,
                "score": 1 - dist,
                "category": category,
            })
        return results

    def get_document_summary(self, file_path: str, category: str) -> dict | None:
        """Fetch the stored summary chunk for a file, or None if absent."""
        try:
            col = self._client.get_collection(collection_name(category))
            res = col.get(
                where={"$and": [
                    {"file_path":  file_path},
                    {"chunk_type": "summary"},
                ]},
                include=["documents", "metadatas"],
            )
        except Exception:
            return None

        if not res or not res.get("ids"):
            return None
        return {
            "summary":  res["documents"][0],
            "metadata": res["metadatas"][0],
        }

    # ------------------------------------------------------------------
    # Metadata & management
    # ------------------------------------------------------------------

    def list_indexed_documents(self, category: str) -> list[dict]:
        """Return unique source files with at least one content chunk in a category."""
        try:
            col = self._client.get_collection(collection_name(category))
            results = col.get(
                where={"chunk_type": "content"},
                include=["metadatas"],
            )
            seen: dict[str, dict] = {}
            for meta in results["metadatas"]:
                fp = meta.get("file_path", "")
                if fp not in seen:
                    seen[fp] = {
                        "file_path": fp,
                        "source_file": meta.get("source_file", ""),
                        "category": meta.get("category", category),
                        "doc_type": meta.get("doc_type", ""),
                        "total_pages": meta.get("total_pages", 0),
                    }
            return list(seen.values())
        except Exception:
            return []

    def collection_stats(self, category: str) -> dict:
        try:
            col = self._client.get_collection(collection_name(category))
            return {"collection": collection_name(category), "chunk_count": col.count()}
        except Exception:
            return {"collection": collection_name(category), "chunk_count": 0}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_or_create_collection(self, category: str):
        return self._client.get_or_create_collection(
            name=collection_name(category),
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.encode(texts, show_progress_bar=False).tolist()
