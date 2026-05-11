"""Configuration for the OpenSearch RAG module."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_BASE_DIR = Path(__file__).parent.parent
load_dotenv(_BASE_DIR / ".env", override=True)

# ------------------------------------------------------------------
# AWS
# ------------------------------------------------------------------
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")

# ------------------------------------------------------------------
# OpenSearch
# ------------------------------------------------------------------
# Hostname only — no https:// prefix, no trailing slash.
# e.g. search-my-domain-abc123.us-east-1.es.amazonaws.com
OPENSEARCH_HOST = os.environ.get("OPENSEARCH_HOST", "")
OPENSEARCH_PORT = int(os.environ.get("OPENSEARCH_PORT", "443"))
OPENSEARCH_USE_SSL = os.environ.get("OPENSEARCH_USE_SSL", "true").lower() != "false"

# ------------------------------------------------------------------
# Bedrock embeddings
# ------------------------------------------------------------------
BEDROCK_EMBEDDING_MODEL = "cohere.embed-english-v3"
EMBEDDING_DIMENSION = 1024

# ------------------------------------------------------------------
# Index settings
# ------------------------------------------------------------------
INDEX_PREFIX = "ong_"                  # index name = ong_{category}
CHUNK_TYPE_CONTENT = "content"
CHUNK_TYPE_SUMMARY = "summary"

# HNSW params — tuned for recall/speed balance on doc-sized corpora.
# ef_construction / m can be raised for better recall at index build cost.
HNSW_EF_CONSTRUCTION = 256
HNSW_M = 16

# ------------------------------------------------------------------
# Retrieval
# ------------------------------------------------------------------
N_DENSE = 12          # dense k-NN candidates
N_BM25 = 12           # BM25 candidates
RRF_K = 60            # RRF fusion constant
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # local cross-encoder

# ------------------------------------------------------------------
# Anthropic
# ------------------------------------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")


def index_name(category: str) -> str:
    return f"{INDEX_PREFIX}{category}"
