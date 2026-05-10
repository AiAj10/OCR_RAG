"""
LangGraph ingestion pipeline.

Graph nodes (executed in sequence):
  validate_file → ocr_extract → chunk_document → embed_and_store
                → generate_summary → finalize

State is passed through each node and enriched at each step.
The generate_summary node is non-fatal: failure logs a warning but does
not block the document from being usable for chat.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import StateGraph, END

from src.ingestion.ocr_processor import OCRProcessor
from src.ingestion.chunker import OCRChunker
from src.ingestion.summarizer import DocumentSummarizer
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Graph state
# ------------------------------------------------------------------

class IngestionState(TypedDict):
    # Inputs
    file_path: str
    category: str
    doc_type: str
    force_reindex: bool
    # Intermediate
    ocr_result: Any       # OCRResult | None
    chunks: list          # list[DocumentChunk]
    # Outputs
    status: str           # "success" | "skipped" | "error"
    message: str
    chunks_stored: int
    summary_status: str   # "ok" | "skipped" | "error"
    error: str


# ------------------------------------------------------------------
# Node functions
# ------------------------------------------------------------------

def validate_file(state: IngestionState, store: VectorStore) -> IngestionState:
    path = Path(state["file_path"])

    if not path.exists():
        return {**state, "status": "error", "error": f"File not found: {path}"}

    if path.suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}:
        return {**state, "status": "error", "error": f"Unsupported file type: {path.suffix}"}

    if not state.get("force_reindex") and store.document_already_indexed(str(path), state["category"]):
        return {
            **state,
            "status": "skipped",
            "message": f"{path.name} already indexed in '{state['category']}'. Use force_reindex=True to re-index.",
        }

    return {**state, "status": "pending", "error": ""}


def ocr_extract(state: IngestionState, ocr: OCRProcessor) -> IngestionState:
    if state["status"] in ("error", "skipped"):
        return state

    try:
        result = ocr.process_file(state["file_path"])
        logger.info("OCR complete: %d pages, file=%s", result.total_pages, Path(state["file_path"]).name)
        return {**state, "ocr_result": result}
    except Exception as e:
        logger.exception("OCR failed")
        return {**state, "status": "error", "error": str(e)}


def chunk_document(state: IngestionState, chunker: OCRChunker) -> IngestionState:
    if state["status"] in ("error", "skipped"):
        return state

    ocr_result = state.get("ocr_result")
    if not ocr_result:
        return {**state, "status": "error", "error": "No OCR result to chunk"}

    try:
        chunks = chunker.chunk(
            ocr_result=ocr_result,
            category=state["category"],
            doc_type=state.get("doc_type", ""),
        )
        logger.info("Created %d chunks", len(chunks))
        return {**state, "chunks": chunks}
    except Exception as e:
        logger.exception("Chunking failed")
        return {**state, "status": "error", "error": str(e)}


def embed_and_store(state: IngestionState, store: VectorStore) -> IngestionState:
    if state["status"] in ("error", "skipped"):
        return state

    chunks = state.get("chunks", [])
    if not chunks:
        return {**state, "status": "error", "error": "No chunks to store"}

    try:
        # If force_reindex, delete old chunks first
        if state.get("force_reindex"):
            removed = store.delete_document(state["file_path"], state["category"])
            if removed:
                logger.info("Removed %d old chunks for re-indexing", removed)

        count = store.add_chunks(chunks, state["category"])
        return {**state, "chunks_stored": count, "status": "success"}
    except Exception as e:
        logger.exception("Vector store write failed")
        return {**state, "status": "error", "error": str(e)}


def generate_summary(
    state: IngestionState,
    summarizer: DocumentSummarizer,
    store: VectorStore,
) -> IngestionState:
    """Non-fatal node: a failed summary does not break the pipeline."""
    if state["status"] != "success":
        return {**state, "summary_status": "skipped"}

    chunks = state.get("chunks", [])
    if not chunks:
        return {**state, "summary_status": "skipped"}

    status, _ = summarizer.generate_and_store(chunks, store, state["category"])
    return {**state, "summary_status": status}


def finalize(state: IngestionState) -> IngestionState:
    if state["status"] == "success":
        fname = Path(state["file_path"]).name
        summary_note = ""
        if state.get("summary_status") == "ok":
            summary_note = " Summary generated."
        elif state.get("summary_status") == "error":
            summary_note = " (Summary generation failed.)"
        msg = (
            f"Successfully indexed '{fname}' into category '{state['category']}'. "
            f"Stored {state.get('chunks_stored', 0)} chunks.{summary_note}"
        )
    elif state["status"] == "skipped":
        msg = state.get("message", "Document skipped.")
    else:
        msg = f"Ingestion failed: {state.get('error', 'unknown error')}"

    logger.info("Ingestion finalized: %s", msg)
    return {**state, "message": msg}


# ------------------------------------------------------------------
# Graph builder
# ------------------------------------------------------------------

def build_ingestion_graph(
    ocr: OCRProcessor | None = None,
    chunker: OCRChunker | None = None,
    store: VectorStore | None = None,
    summarizer: DocumentSummarizer | None = None,
):
    """
    Build and compile the LangGraph ingestion pipeline.

    Dependencies are injected so the graph is testable and the heavy
    models (PaddleOCR, sentence-transformers, Anthropic) are created once.
    """
    _ocr = ocr or OCRProcessor()
    _chunker = chunker or OCRChunker()
    _store = store or VectorStore()
    _summarizer = summarizer or DocumentSummarizer()

    # Wrap node functions with injected dependencies
    def _validate(state):    return validate_file(state, _store)
    def _ocr_node(state):    return ocr_extract(state, _ocr)
    def _chunk(state):       return chunk_document(state, _chunker)
    def _store_node(state):  return embed_and_store(state, _store)
    def _summary(state):     return generate_summary(state, _summarizer, _store)
    def _fin(state):         return finalize(state)

    # Routing: skip downstream nodes if already done or errored
    def route_after_validate(state):
        if state["status"] in ("error", "skipped"):
            return "finalize"
        return "ocr_extract"

    def route_after_ocr(state):
        return "finalize" if state["status"] == "error" else "chunk_document"

    def route_after_chunk(state):
        return "finalize" if state["status"] == "error" else "embed_and_store"

    def route_after_store(state):
        # If store failed, skip summary entirely
        return "finalize" if state["status"] != "success" else "generate_summary"

    graph = StateGraph(IngestionState)
    graph.add_node("validate_file", _validate)
    graph.add_node("ocr_extract", _ocr_node)
    graph.add_node("chunk_document", _chunk)
    graph.add_node("embed_and_store", _store_node)
    graph.add_node("generate_summary", _summary)
    graph.add_node("finalize", _fin)

    graph.set_entry_point("validate_file")
    graph.add_conditional_edges("validate_file", route_after_validate, {
        "ocr_extract": "ocr_extract",
        "finalize": "finalize",
    })
    graph.add_conditional_edges("ocr_extract", route_after_ocr, {
        "chunk_document": "chunk_document",
        "finalize": "finalize",
    })
    graph.add_conditional_edges("chunk_document", route_after_chunk, {
        "embed_and_store": "embed_and_store",
        "finalize": "finalize",
    })
    graph.add_conditional_edges("embed_and_store", route_after_store, {
        "generate_summary": "generate_summary",
        "finalize": "finalize",
    })
    graph.add_edge("generate_summary", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()


# ------------------------------------------------------------------
# Convenience runner
# ------------------------------------------------------------------

class IngestionPipeline:
    """High-level interface used by the UI."""

    def __init__(self):
        self._ocr = OCRProcessor()
        self._chunker = OCRChunker()
        self._store = VectorStore()
        self._graph = build_ingestion_graph(self._ocr, self._chunker, self._store)

    @property
    def store(self) -> VectorStore:
        return self._store

    def ingest(
        self,
        file_path: str,
        category: str,
        doc_type: str = "",
        force_reindex: bool = False,
    ) -> dict:
        initial_state: IngestionState = {
            "file_path": file_path,
            "category": category,
            "doc_type": doc_type,
            "force_reindex": force_reindex,
            "ocr_result": None,
            "chunks": [],
            "status": "pending",
            "message": "",
            "chunks_stored": 0,
            "summary_status": "skipped",
            "error": "",
        }
        result = self._graph.invoke(initial_state)
        return {
            "status": result["status"],
            "message": result["message"],
            "chunks_stored": result.get("chunks_stored", 0),
            "summary_status": result.get("summary_status", "skipped"),
            "error": result.get("error", ""),
        }
