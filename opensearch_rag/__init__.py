"""
OpenSearch-backed RAG module.

Mirrors the architecture of src/ but swaps:
  ChromaDB          → AWS OpenSearch Service 2.11 (SigV4 auth)
  sentence-transformers embeddings → Bedrock cohere.embed-english-v3 (1024-dim)
  in-memory BM25    → OpenSearch native BM25 (match query)

Ingestion is handled by a separate repo; this module covers:
  retrieval/        — embedder, OpenSearch store, hybrid search
  agents/           — LangGraph doc-chat agent
  api/              — FastAPI endpoints

Entry point:
  uvicorn opensearch_rag.api.main:app --reload
"""
