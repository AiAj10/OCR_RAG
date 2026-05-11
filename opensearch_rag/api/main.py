"""
FastAPI backend — OpenSearch edition.

Mirrors src/api/main.py but:
  - Backed by OpenSearch + Bedrock instead of ChromaDB + sentence-transformers
  - Ingestion endpoints removed (owned by a separate pipeline repo)
  - Index management endpoint added (create index if absent)

Run:
    uvicorn opensearch_rag.api.main:app --reload --port 8001

Endpoints:
    POST  /auth/login
    GET   /health
    GET   /categories
    GET   /documents/{category}           list indexed docs
    GET   /stats/{category}               index stats
    POST  /search                         cross-category hybrid search
    POST  /chat/document                  per-document LangGraph chat
    GET   /index/{category}/create        create index with kNN mapping
"""
from __future__ import annotations

import os
import time
from typing import Optional

import jwt
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from opensearch_rag.agents.doc_chat import DocumentChatService
from opensearch_rag.retrieval.hybrid_retrieval import HybridRetriever
from opensearch_rag.retrieval.opensearch_store import OpenSearchStore

# ------------------------------------------------------------------
# App
# ------------------------------------------------------------------

app = FastAPI(title="Document Intelligence API — OpenSearch", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JWT_SECRET    = os.environ.get("JWT_SECRET", "rag-secret-key-change-in-prod")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = 8

security = HTTPBearer()

# Singletons
_store: OpenSearchStore | None = None
_retriever: HybridRetriever | None = None
_doc_chat: DocumentChatService | None = None


def get_store() -> OpenSearchStore:
    global _store
    if _store is None:
        _store = OpenSearchStore()
    return _store


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(get_store())
    return _retriever


def get_doc_chat() -> DocumentChatService:
    global _doc_chat
    if _doc_chat is None:
        _doc_chat = DocumentChatService(store=get_store(), retriever=get_retriever())
    return _doc_chat


# ------------------------------------------------------------------
# JWT helpers
# ------------------------------------------------------------------

def create_token(user: dict) -> str:
    payload = {
        "sub":                user["username"],
        "role":               user.get("role"),
        "allowed_categories": user.get("allowed_categories"),
        "exp":                time.time() + JWT_EXPIRY_HOURS * 3600,
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


def current_user(creds: HTTPAuthorizationCredentials = Depends(security)) -> dict:
    return decode_token(creds.credentials)


def resolve_categories(user: dict, requested: list[str] | None = None) -> list[str]:
    allowed = user.get("allowed_categories", [])
    if allowed == "__all__":
        return requested or []
    if requested:
        return [c for c in requested if c in allowed]
    return allowed


# ------------------------------------------------------------------
# Auth
# ------------------------------------------------------------------

class LoginRequest(BaseModel):
    username: str
    password: str
    allowed_categories: list[str] = []
    role: str = "analyst"


class LoginResponse(BaseModel):
    token: str
    username: str
    role: str
    allowed_categories: list[str]


@app.post("/auth/login", response_model=LoginResponse)
def login(req: LoginRequest):
    """
    Minimal login — validates against users.json if present, otherwise
    issues a token directly (useful when auth is handled upstream via IAM).
    For production, replace with your org's IdP integration.
    """
    from pathlib import Path
    import json

    users_file = Path(__file__).parent.parent.parent / "users.json"
    if users_file.exists():
        db = json.loads(users_file.read_text()).get("users", {})
        record = db.get(req.username)
        if not record or record.get("password") != req.password:
            raise HTTPException(status_code=401, detail="Invalid credentials")
        role = record.get("role", "analyst")
        allowed = record.get("allowed_categories", [])
    else:
        # No users.json — trust the caller (useful in VPC-only deployments)
        role = req.role
        allowed = req.allowed_categories

    token = create_token({"username": req.username, "role": role, "allowed_categories": allowed})
    return LoginResponse(
        token=token,
        username=req.username,
        role=role,
        allowed_categories=allowed if isinstance(allowed, list) else [],
    )


# ------------------------------------------------------------------
# Health / misc
# ------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "backend": "opensearch"}


# ------------------------------------------------------------------
# Categories & documents
# ------------------------------------------------------------------

@app.get("/categories")
def list_categories(user: dict = Depends(current_user)):
    allowed = user.get("allowed_categories", [])
    return {"categories": allowed if isinstance(allowed, list) else []}


@app.get("/documents/{category}")
def list_documents(category: str, user: dict = Depends(current_user)):
    allowed = resolve_categories(user)
    if category not in allowed and allowed != "__all__":
        raise HTTPException(status_code=403, detail="Access denied to this category")

    store = get_store()
    indexed_docs = store.list_indexed_documents(category)
    stats = store.index_stats(category)
    return {
        "indexed_documents": indexed_docs,
        "indexed_count":     len(indexed_docs),
        "total_chunks":      stats["chunk_count"],
    }


@app.get("/stats/{category}")
def category_stats(category: str, user: dict = Depends(current_user)):
    allowed = resolve_categories(user)
    if category not in allowed and allowed != "__all__":
        raise HTTPException(status_code=403, detail="Access denied")
    return get_store().index_stats(category)


# ------------------------------------------------------------------
# Index management
# ------------------------------------------------------------------

@app.post("/index/{category}/create")
def create_index(category: str, user: dict = Depends(current_user)):
    """Create the OpenSearch index for a category if it doesn't already exist."""
    allowed = resolve_categories(user)
    if category not in allowed and allowed != "__all__":
        raise HTTPException(status_code=403, detail="Access denied")

    created = get_store().create_index_if_absent(category)
    return {"category": category, "created": created}


# ------------------------------------------------------------------
# Cross-category search
# ------------------------------------------------------------------

class SearchRequest(BaseModel):
    query: str
    categories: list[str]
    n_results: int = 8
    doc_type_filter: Optional[str] = None


class ChunkResult(BaseModel):
    text: str
    source_file: str
    category: str
    page_number: int | str
    doc_type: str
    retrieval_method: str
    rerank_score: float
    rrf_score: float
    score: float
    chunk_index: int = 0
    total_pages: int = 0


class SearchResponse(BaseModel):
    chunks: list[ChunkResult]
    error: str = ""


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, user: dict = Depends(current_user)):
    allowed = resolve_categories(user)
    valid_cats = (
        req.categories if allowed == "__all__"
        else [c for c in req.categories if c in allowed]
    )
    if not valid_cats:
        raise HTTPException(status_code=403, detail="No authorized categories selected")

    retriever = get_retriever()
    results = retriever.search(
        query=req.query,
        categories=valid_cats,
        n_results=req.n_results,
        doc_type_filter=req.doc_type_filter,
    )

    chunks = []
    for c in results:
        m = c.get("metadata", {})
        chunks.append(ChunkResult(
            text=c["text"],
            source_file=m.get("source_file", ""),
            category=m.get("category", c.get("category", "")),
            page_number=m.get("page_number", ""),
            doc_type=m.get("doc_type", ""),
            retrieval_method=c.get("retrieval_method", ""),
            rerank_score=round(c.get("rerank_score", 0.0), 4),
            rrf_score=round(c.get("rrf_score", 0.0), 5),
            score=round(c.get("score", 0.0), 3),
            chunk_index=m.get("chunk_index", 0),
            total_pages=m.get("total_pages", 0),
        ))

    return SearchResponse(chunks=chunks)


# ------------------------------------------------------------------
# Document-scoped chat (LangGraph)
# ------------------------------------------------------------------

class DocChatMessage(BaseModel):
    role: str
    content: str


class DocChatRequest(BaseModel):
    query: str
    file_path: str
    category: str
    filename: str
    conversation_history: list[DocChatMessage] = []
    n_chunks: int = 6


class DocChatResponse(BaseModel):
    response: str
    chunks: list[ChunkResult]
    error: str = ""


@app.post("/chat/document", response_model=DocChatResponse)
def chat_document(req: DocChatRequest, user: dict = Depends(current_user)):
    allowed = resolve_categories(user)
    if req.category not in allowed and allowed != "__all__":
        raise HTTPException(status_code=403, detail="Access denied")

    svc = get_doc_chat()
    result = svc.chat(
        query=req.query,
        file_path=req.file_path,
        category=req.category,
        filename=req.filename,
        conversation_history=[m.model_dump() for m in req.conversation_history],
        n_chunks=req.n_chunks,
    )

    chunks = []
    for c in result.get("chunks", []):
        chunks.append(ChunkResult(
            text=c["text"],
            source_file=c.get("source_file", ""),
            category=c.get("category", ""),
            page_number=c.get("page_number", ""),
            doc_type=c.get("doc_type", ""),
            retrieval_method=c.get("retrieval_method", ""),
            rerank_score=c.get("rerank_score", 0.0),
            rrf_score=c.get("rrf_score", 0.0),
            score=c.get("score", 0.0),
            chunk_index=c.get("chunk_index", 0),
            total_pages=c.get("total_pages", 0),
        ))

    return DocChatResponse(
        response=result.get("response", ""),
        chunks=chunks,
        error=result.get("error", ""),
    )


# ------------------------------------------------------------------
# Document summary
# ------------------------------------------------------------------

@app.get("/documents/{category}/{filename}/summary")
def document_summary(
    category: str,
    filename: str,
    file_path: str,
    user: dict = Depends(current_user),
):
    allowed = resolve_categories(user)
    if category not in allowed and allowed != "__all__":
        raise HTTPException(status_code=403, detail="Access denied")

    result = get_store().get_document_summary(file_path, category)
    if not result:
        return {"summary": None, "generated_at": "", "summary_model": ""}

    meta = result["metadata"]
    return {
        "summary":       result["summary"],
        "generated_at":  meta.get("generated_at", ""),
        "summary_model": meta.get("summary_model", ""),
    }
