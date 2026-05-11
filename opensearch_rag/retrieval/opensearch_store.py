"""
OpenSearch 2.11 vector store.

Index design
------------
One index per category: ong_{category}  (matches the existing ChromaDB naming).

Each document in the index represents one text chunk with fields:
  chunk_id            keyword   — unique ID (UUID)
  text                text      — full chunk text (BM25-searchable)
  embedding           knn_vector — 1024-dim Cohere vector (cosine HNSW)
  source_file         keyword   — filename only
  file_path           keyword   — absolute path (used for doc-scoped search)
  category            keyword
  doc_type            keyword
  chunk_type          keyword   — "content" | "summary"
  page_number         integer
  chunk_index         integer
  chunk_count_on_page integer
  total_pages         integer
  ocr_confidence      float

Auth
----
SigV4 via requests-aws4auth. Credentials are resolved by boto3 in the
standard order (env vars → ~/.aws → instance profile / task role).

Search methods
--------------
dense_search()     — k-NN query on the embedding field
bm25_search()      — match query on the text field
Both support optional `file_path` scoping for doc-scoped chat.
"""
from __future__ import annotations

import logging
from typing import Any

import boto3
from opensearchpy import OpenSearch, RequestsHttpConnection
from requests_aws4auth import AWS4Auth

from opensearch_rag.config import (
    AWS_REGION,
    CHUNK_TYPE_CONTENT,
    EMBEDDING_DIMENSION,
    HNSW_EF_CONSTRUCTION,
    HNSW_M,
    OPENSEARCH_HOST,
    OPENSEARCH_PORT,
    OPENSEARCH_USE_SSL,
    index_name,
)
from opensearch_rag.retrieval.embedder import BedrockCohereEmbedder

logger = logging.getLogger(__name__)


class OpenSearchStore:
    """
    Wraps an AWS OpenSearch 2.11 cluster.

    Ingestion is owned by a separate pipeline; this class focuses on:
      - Index creation / existence check (create_index_if_absent)
      - Dense k-NN search
      - BM25 search
      - Doc-level metadata helpers (list_indexed_documents, document_already_indexed)
    """

    def __init__(
        self,
        host: str = OPENSEARCH_HOST,
        port: int = OPENSEARCH_PORT,
        use_ssl: bool = OPENSEARCH_USE_SSL,
        region: str = AWS_REGION,
        embedder: BedrockCohereEmbedder | None = None,
    ):
        if not host:
            raise ValueError(
                "OPENSEARCH_HOST is not set. Add it to .env or set the env var."
            )

        self._region = region
        self._embedder = embedder or BedrockCohereEmbedder()

        credentials = boto3.Session().get_credentials().resolve()
        awsauth = AWS4Auth(
            credentials.access_key,
            credentials.secret_key,
            region,
            "es",
            session_token=credentials.token,
        )

        self._client = OpenSearch(
            hosts=[{"host": host, "port": port}],
            http_auth=awsauth,
            use_ssl=use_ssl,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            pool_maxsize=20,
        )
        logger.info("OpenSearch client ready — host=%s port=%d", host, port)

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def create_index_if_absent(self, category: str) -> bool:
        """Create the category index with kNN mapping if it doesn't exist.

        Returns True if created, False if it already existed.
        """
        idx = index_name(category)
        if self._client.indices.exists(idx):
            return False

        body = {
            "settings": {
                "index.knn": True,
                "number_of_shards": 1,
                "number_of_replicas": 1,
                "refresh_interval": "1s",
            },
            "mappings": {
                "properties": {
                    "chunk_id":            {"type": "keyword"},
                    "text":                {"type": "text", "analyzer": "standard"},
                    "embedding": {
                        "type":      "knn_vector",
                        "dimension": EMBEDDING_DIMENSION,
                        "method": {
                            "name":       "hnsw",
                            "space_type": "cosinesimil",
                            "engine":     "nmslib",
                            "parameters": {
                                "ef_construction": HNSW_EF_CONSTRUCTION,
                                "m":               HNSW_M,
                            },
                        },
                    },
                    "source_file":         {"type": "keyword"},
                    "file_path":           {"type": "keyword"},
                    "category":            {"type": "keyword"},
                    "doc_type":            {"type": "keyword"},
                    "chunk_type":          {"type": "keyword"},
                    "page_number":         {"type": "integer"},
                    "chunk_index":         {"type": "integer"},
                    "chunk_count_on_page": {"type": "integer"},
                    "total_pages":         {"type": "integer"},
                    "ocr_confidence":      {"type": "float"},
                }
            },
        }
        self._client.indices.create(index=idx, body=body)
        logger.info("Created index '%s'", idx)
        return True

    # ------------------------------------------------------------------
    # Dense search (k-NN)
    # ------------------------------------------------------------------

    def dense_search(
        self,
        query: str,
        category: str,
        n_results: int = 12,
        file_path: str | None = None,
        doc_type_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """k-NN search with optional file_path / doc_type filter."""
        vector = self._embedder.embed_query(query)
        filter_clauses = self._build_filters(file_path, doc_type_filter)

        knn_body: dict[str, Any] = {"vector": vector, "k": n_results}
        if filter_clauses:
            knn_body["filter"] = {"bool": {"must": filter_clauses}}

        body = {
            "size": n_results,
            "query": {"knn": {"embedding": knn_body}},
            "_source": {"excludes": ["embedding"]},
        }
        return self._execute_search(category, body, method="dense")

    # ------------------------------------------------------------------
    # BM25 search
    # ------------------------------------------------------------------

    def bm25_search(
        self,
        query: str,
        category: str,
        n_results: int = 12,
        file_path: str | None = None,
        doc_type_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Standard BM25 search via OpenSearch match query."""
        filter_clauses = self._build_filters(file_path, doc_type_filter)
        body = {
            "size": n_results,
            "query": {
                "bool": {
                    "must":   [{"match": {"text": {"query": query}}}],
                    "filter": filter_clauses,
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        return self._execute_search(category, body, method="bm25")

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def document_already_indexed(self, file_path: str, category: str) -> bool:
        idx = index_name(category)
        if not self._client.indices.exists(idx):
            return False
        body = {
            "size": 1,
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"file_path":   file_path}},
                        {"term": {"chunk_type":  CHUNK_TYPE_CONTENT}},
                    ]
                }
            },
            "_source": False,
        }
        try:
            resp = self._client.search(index=idx, body=body)
            return resp["hits"]["total"]["value"] > 0
        except Exception:
            return False

    def list_indexed_documents(self, category: str) -> list[dict]:
        """Return unique source files with at least one content chunk."""
        idx = index_name(category)
        if not self._client.indices.exists(idx):
            return []
        body = {
            "size": 0,
            "query": {"term": {"chunk_type": CHUNK_TYPE_CONTENT}},
            "aggs": {
                "by_file": {
                    "terms": {"field": "file_path", "size": 1000},
                    "aggs": {
                        "source_file": {"terms": {"field": "source_file", "size": 1}},
                        "doc_type":    {"terms": {"field": "doc_type",    "size": 1}},
                        "total_pages": {"max":   {"field": "total_pages"}},
                    },
                }
            },
        }
        try:
            resp = self._client.search(index=idx, body=body)
        except Exception as e:
            logger.warning("list_indexed_documents failed for '%s': %s", category, e)
            return []

        docs = []
        for bucket in resp["aggregations"]["by_file"]["buckets"]:
            fp = bucket["key"]
            docs.append({
                "file_path":   fp,
                "source_file": (bucket["source_file"]["buckets"] or [{}])[0].get("key", ""),
                "category":    category,
                "doc_type":    (bucket["doc_type"]["buckets"] or [{}])[0].get("key", ""),
                "total_pages": int(bucket["total_pages"]["value"] or 0),
            })
        return docs

    def get_document_summary(self, file_path: str, category: str) -> dict | None:
        idx = index_name(category)
        if not self._client.indices.exists(idx):
            return None
        body = {
            "size": 1,
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"file_path":  file_path}},
                        {"term": {"chunk_type": "summary"}},
                    ]
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        try:
            resp = self._client.search(index=idx, body=body)
            hits = resp["hits"]["hits"]
            if not hits:
                return None
            src = hits[0]["_source"]
            return {"summary": src.get("text", ""), "metadata": src}
        except Exception:
            return None

    def index_stats(self, category: str) -> dict:
        idx = index_name(category)
        try:
            stats = self._client.indices.stats(index=idx)
            count = stats["indices"][idx]["total"]["docs"]["count"]
        except Exception:
            count = 0
        return {"index": idx, "chunk_count": count}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_filters(
        self,
        file_path: str | None,
        doc_type_filter: str | None,
    ) -> list[dict]:
        clauses: list[dict] = [{"term": {"chunk_type": CHUNK_TYPE_CONTENT}}]
        if file_path:
            clauses.append({"term": {"file_path": file_path}})
        if doc_type_filter:
            clauses.append({"term": {"doc_type": doc_type_filter}})
        return clauses

    def _execute_search(
        self,
        category: str,
        body: dict,
        method: str,
    ) -> list[dict[str, Any]]:
        idx = index_name(category)
        if not self._client.indices.exists(idx):
            return []
        try:
            resp = self._client.search(index=idx, body=body)
        except Exception as e:
            logger.warning("Search failed on '%s': %s", idx, e)
            return []

        results = []
        for hit in resp["hits"]["hits"]:
            src = hit["_source"]
            results.append({
                "text":             src.get("text", ""),
                "metadata":         {k: v for k, v in src.items() if k != "text"},
                "score":            hit["_score"] or 0.0,
                "category":         category,
                "retrieval_method": method,
            })
        return results
