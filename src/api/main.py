"""FastAPI backend for ONG RAG Application."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import Optional
import jwt
import time

from src.access_control import AccessControl
from src.config import DATA_DIR, ACTIVE_CATEGORIES
from src.ingestion.ingestion_graph import IngestionPipeline
from src.agents.chat_agent import ChatAgent
from src.agents.doc_chat import DocumentChatService
from src.retrieval.vector_store import VectorStore

# ------------------------------------------------------------------
# App setup
# ------------------------------------------------------------------

app = FastAPI(title="ONG Document Intelligence API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JWT_SECRET = os.environ.get("JWT_SECRET", "ong-rag-secret-key-change-in-prod")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = 8

security = HTTPBearer()

# Singleton heavy objects (loaded once on first use)
_pipeline: IngestionPipeline | None = None
_store: VectorStore | None = None
_chat_agent: ChatAgent | None = None
_doc_chat: DocumentChatService | None = None

# Background ingestion status: "{category}/{filename}" -> "indexing"|"indexed"|"error: ..."
_ingest_status: dict[str, str] = {}
_ingest_lock = threading.Lock()


def get_pipeline() -> IngestionPipeline:
    global _pipeline, _store
    if _pipeline is None:
        _pipeline = IngestionPipeline()
        _store = _pipeline.store
    return _pipeline


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = get_pipeline().store
    return _store


def get_chat_agent() -> ChatAgent:
    global _chat_agent
    if _chat_agent is None:
        _chat_agent = ChatAgent(store=get_store())
    return _chat_agent


def get_doc_chat() -> DocumentChatService:
    global _doc_chat
    if _doc_chat is None:
        _doc_chat = DocumentChatService(store=get_store())
    return _doc_chat


def _run_background_ingest(file_path: str, category: str, key: str) -> None:
    """Runs in a daemon thread; updates _ingest_status when done."""
    try:
        pipeline = get_pipeline()
        result = pipeline.ingest(file_path=file_path, category=category, force_reindex=False)
        final = "indexed" if result["status"] in ("success", "skipped") else f"error: {result['error']}"
    except Exception as e:
        final = f"error: {e}"
    with _ingest_lock:
        _ingest_status[key] = final


# ------------------------------------------------------------------
# JWT helpers
# ------------------------------------------------------------------

def create_token(user: dict) -> str:
    payload = {
        "sub": user["username"],
        "role": user.get("role"),
        "allowed_categories": user.get("allowed_categories"),
        "exp": time.time() + JWT_EXPIRY_HOURS * 3600,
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


def resolve_allowed_categories(user: dict) -> list[str]:
    allowed = user.get("allowed_categories", [])
    if allowed == "__all__":
        return sorted(ACTIVE_CATEGORIES)
    return sorted(set(allowed) & set(ACTIVE_CATEGORIES))


# ------------------------------------------------------------------
# Auth
# ------------------------------------------------------------------

class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    token: str
    username: str
    role: str
    allowed_categories: list[str]


@app.post("/auth/login", response_model=LoginResponse)
def login(req: LoginRequest):
    ac = AccessControl()
    user = ac.authenticate(req.username, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    allowed = resolve_allowed_categories(user)
    token = create_token({**user, "allowed_categories": user["allowed_categories"]})
    return LoginResponse(
        token=token,
        username=user["username"],
        role=user.get("role", "analyst"),
        allowed_categories=allowed,
    )


# ------------------------------------------------------------------
# Categories
# ------------------------------------------------------------------

@app.get("/categories")
def list_categories(user: dict = Depends(current_user)):
    return {"categories": resolve_allowed_categories(user)}


# ------------------------------------------------------------------
# Documents
# ------------------------------------------------------------------

@app.get("/documents/{category}")
def list_documents(category: str, user: dict = Depends(current_user)):
    allowed = resolve_allowed_categories(user)
    if category not in allowed:
        raise HTTPException(status_code=403, detail="Access denied to this category")

    cat_dir = DATA_DIR / category
    if not cat_dir.exists():
        return {"files": [], "indexed": []}

    files = sorted([
        {"name": f.name, "path": str(f), "size_kb": round(f.stat().st_size / 1024, 1)}
        for f in cat_dir.iterdir()
        if f.is_file() and not f.name.startswith(".")
    ], key=lambda x: x["name"])

    store = get_store()
    indexed_docs = store.list_indexed_documents(category)
    indexed_names = {d["source_file"] for d in indexed_docs}

    for f in files:
        f["indexed"] = f["name"] in indexed_names

    stats = store.collection_stats(category)

    return {
        "files": files,
        "indexed_count": len(indexed_names),
        "total_chunks": stats["chunk_count"],
        "indexed_documents": indexed_docs,
    }


# ------------------------------------------------------------------
# Ingestion
# ------------------------------------------------------------------

class IngestRequest(BaseModel):
    file_path: str
    category: str
    doc_type: str = ""
    force_reindex: bool = False


class IngestResponse(BaseModel):
    status: str
    message: str
    chunks_stored: int
    error: str


@app.post("/ingest", response_model=IngestResponse)
def ingest_document(req: IngestRequest, user: dict = Depends(current_user)):
    allowed = resolve_allowed_categories(user)
    if req.category not in allowed:
        raise HTTPException(status_code=403, detail="Access denied to this category")

    pipeline = get_pipeline()
    result = pipeline.ingest(
        file_path=req.file_path,
        category=req.category,
        doc_type=req.doc_type,
        force_reindex=req.force_reindex,
    )
    return IngestResponse(**result)


# ------------------------------------------------------------------
# Chat
# ------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    query: str
    selected_categories: list[str]
    doc_type_filter: Optional[str] = None
    conversation_history: list[ChatMessage] = []


class SourceRef(BaseModel):
    file: str
    category: str
    page: int | str
    doc_type: str
    score: float
    retrieval_method: str = ""
    rerank_score: float = 0.0
    rrf_score: float = 0.0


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


class ChatResponse(BaseModel):
    response: str
    chunks: list[ChunkResult]   # all retrieved chunks for the evidence panel
    sources: list[SourceRef]
    error: str


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, user: dict = Depends(current_user)):
    allowed = resolve_allowed_categories(user)

    valid_cats = [c for c in req.selected_categories if c in allowed]
    if not valid_cats:
        raise HTTPException(status_code=403, detail="No authorized categories selected")

    agent = get_chat_agent()
    result = agent.chat(
        query=req.query,
        allowed_categories=allowed,
        selected_categories=valid_cats,
        doc_type_filter=req.doc_type_filter or None,
        conversation_history=[m.model_dump() for m in req.conversation_history],
    )
    return ChatResponse(
        response=result["response"],
        chunks=[ChunkResult(**c) for c in result.get("chunks", [])],
        sources=[SourceRef(**s) for s in result.get("sources", [])],
        error=result.get("error", ""),
    )


# ------------------------------------------------------------------
# Stats
# ------------------------------------------------------------------

@app.get("/stats/{category}")
def category_stats(category: str, user: dict = Depends(current_user)):
    allowed = resolve_allowed_categories(user)
    if category not in allowed:
        raise HTTPException(status_code=403, detail="Access denied")
    return get_store().collection_stats(category)


@app.get("/health")
def health():
    return {"status": "ok"}


# ------------------------------------------------------------------
# Document Library — preview, open (auto-ingest), status
# ------------------------------------------------------------------

@app.get("/preview/{category}/{filename}")
def preview_document(
    category: str,
    filename: str,
    token: str = Query(..., description="JWT passed as query param for iframe auth"),
):
    """Serve the raw PDF file for browser preview (iframe-friendly)."""
    # Validate token manually (can't use Authorization header from iframe)
    user = decode_token(token)
    allowed = resolve_allowed_categories(user)
    if category not in allowed:
        raise HTTPException(status_code=403, detail="Access denied")

    file_path = DATA_DIR / category / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        path=str(file_path),
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )


@app.get("/library/{category}")
def library_list(category: str, user: dict = Depends(current_user)):
    """List all files in a category with their indexing status."""
    allowed = resolve_allowed_categories(user)
    if category not in allowed:
        raise HTTPException(status_code=403, detail="Access denied")

    cat_dir = DATA_DIR / category
    if not cat_dir.exists():
        return {"files": []}

    store = get_store()
    indexed_names = {d["source_file"] for d in store.list_indexed_documents(category)}

    files = []
    for f in sorted(cat_dir.iterdir()):
        if not f.is_file() or f.name.startswith("."):
            continue
        key = f"{category}/{f.name}"
        bg_status = _ingest_status.get(key, "")
        if f.name in indexed_names:
            status = "indexed"
        elif bg_status.startswith("error"):
            status = bg_status
        elif bg_status == "indexing":
            status = "indexing"
        else:
            status = "not_indexed"
        files.append({
            "name": f.name,
            "path": str(f),
            "size_kb": round(f.stat().st_size / 1024, 1),
            "status": status,
        })

    return {"files": files}


@app.post("/library/{category}/{filename}/open")
def open_document(
    category: str,
    filename: str,
    user: dict = Depends(current_user),
):
    """
    Open a document for preview.
    Triggers background ingestion if the document hasn't been indexed yet.
    Returns current indexing status immediately (client polls /library/status).
    """
    allowed = resolve_allowed_categories(user)
    if category not in allowed:
        raise HTTPException(status_code=403, detail="Access denied")

    file_path = DATA_DIR / category / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    store = get_store()
    already_indexed = store.document_already_indexed(str(file_path), category)

    key = f"{category}/{filename}"
    if not already_indexed:
        with _ingest_lock:
            current = _ingest_status.get(key, "")
        # Only start a new thread if not already running
        if current not in ("indexing", "indexed"):
            with _ingest_lock:
                _ingest_status[key] = "indexing"
            t = threading.Thread(
                target=_run_background_ingest,
                args=(str(file_path), category, key),
                daemon=True,
            )
            t.start()
        ingest_status = _ingest_status.get(key, "indexing")
    else:
        ingest_status = "indexed"

    return {
        "filename": filename,
        "category": category,
        "file_path": str(file_path),
        "ingest_status": ingest_status,
    }


@app.get("/library/{category}/{filename}/status")
def ingest_status(
    category: str,
    filename: str,
    user: dict = Depends(current_user),
):
    """Poll this endpoint while ingest_status == 'indexing'."""
    allowed = resolve_allowed_categories(user)
    if category not in allowed:
        raise HTTPException(status_code=403, detail="Access denied")

    store = get_store()
    file_path = str(DATA_DIR / category / filename)
    key = f"{category}/{filename}"

    already_indexed = store.document_already_indexed(file_path, category)
    if already_indexed:
        with _ingest_lock:
            _ingest_status[key] = "indexed"

    status = _ingest_status.get(key, "indexed" if already_indexed else "not_indexed")
    return {"ingest_status": status}


@app.get("/library/{category}/{filename}/summary")
def document_summary(
    category: str,
    filename: str,
    user: dict = Depends(current_user),
):
    """Fetch the stored summary chunk for a document, if available."""
    allowed = resolve_allowed_categories(user)
    if category not in allowed:
        raise HTTPException(status_code=403, detail="Access denied")

    store = get_store()
    file_path = str(DATA_DIR / category / filename)
    result = store.get_document_summary(file_path, category)

    if not result:
        return {
            "summary": None,
            "generated_at": "",
            "summary_model": "",
        }

    meta = result["metadata"]
    return {
        "summary":       result["summary"],
        "generated_at":  meta.get("generated_at", ""),
        "summary_model": meta.get("summary_model", ""),
    }


# ------------------------------------------------------------------
# Document-scoped chat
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


class DocChatResponse(BaseModel):
    response: str
    chunks: list[ChunkResult]
    error: str


@app.post("/chat/document", response_model=DocChatResponse)
def chat_document(req: DocChatRequest, user: dict = Depends(current_user)):
    allowed = resolve_allowed_categories(user)
    if req.category not in allowed:
        raise HTTPException(status_code=403, detail="Access denied")

    svc = get_doc_chat()
    result = svc.chat(
        query=req.query,
        file_path=req.file_path,
        category=req.category,
        filename=req.filename,
        conversation_history=[m.model_dump() for m in req.conversation_history],
    )
    return DocChatResponse(
        response=result["response"],
        chunks=[ChunkResult(**c) for c in result.get("chunks", [])],
        error=result.get("error", ""),
    )
