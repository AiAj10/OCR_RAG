"""
LangGraph document chat agent — OpenSearch edition.

Graph:
    retrieve_chunks → generate_response → END

Identical structure to src/agents/doc_chat.py; the only difference is
the injected retriever uses OpenSearch instead of ChromaDB.

Future nodes slot in the same way:
    classify_intent → router →
      ├─ qa:        retrieve_chunks → generate_response
      ├─ summarize: fetch_summary   → return_summary
      └─ extract:   extract_fields  → format_table
"""
from __future__ import annotations

import logging
import os
from typing import Literal, TypedDict

import anthropic
from langgraph.graph import END, StateGraph

from opensearch_rag.config import ANTHROPIC_MODEL
from opensearch_rag.retrieval.hybrid_retrieval import HybridRetriever
from opensearch_rag.retrieval.opensearch_store import OpenSearchStore

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# State
# ------------------------------------------------------------------

class DocMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class DocChatState(TypedDict):
    # Inputs
    query: str
    file_path: str
    category: str
    filename: str
    conversation_history: list[DocMessage]
    n_chunks: int
    intent: str          # reserved for future intent routing; default "qa"
    # Intermediate
    retrieved_chunks: list[dict]
    # Outputs
    response: str
    chunks: list[dict]
    error: str


# ------------------------------------------------------------------
# Nodes
# ------------------------------------------------------------------

def retrieve_chunks(state: DocChatState, retriever: HybridRetriever) -> DocChatState:
    raw = retriever.search_in_document(
        query=state["query"],
        file_path=state["file_path"],
        category=state["category"],
        n_results=state.get("n_chunks", 6),
    )
    return {**state, "retrieved_chunks": raw}


def generate_response(state: DocChatState, client: anthropic.Anthropic) -> DocChatState:
    raw_chunks = state.get("retrieved_chunks", [])

    if not raw_chunks:
        return {
            **state,
            "response": (
                "This document has not been indexed yet or contains no matching content. "
                "Please wait for indexing to complete and try again."
            ),
            "chunks": [],
        }

    parts = []
    for i, c in enumerate(raw_chunks, 1):
        m = c["metadata"]
        parts.append(
            f"[Excerpt {i} — {state['filename']}, page {m.get('page_number', '?')}]\n{c['text']}"
        )
    context = "\n\n---\n\n".join(parts)

    system = (
        f"You are an expert analyst reviewing the document '{state['filename']}'.\n"
        "Answer questions using only the provided document excerpts.\n"
        "Cite page numbers when referencing specific content.\n"
        "If the excerpts do not contain the answer, say so clearly."
    )

    history = list(state.get("conversation_history") or [])
    history.append({
        "role": "user",
        "content": f"<document_context>\n{context}\n</document_context>\n\nQuestion: {state['query']}",
    })

    try:
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=1536,
            system=system,
            messages=history,
        )
        answer = "\n".join(b.text for b in response.content if hasattr(b, "text"))
    except Exception as e:
        logger.exception("Claude call failed in doc chat")
        return {**state, "error": str(e), "response": "", "chunks": []}

    shaped = []
    for c in raw_chunks:
        m = c["metadata"]
        shaped.append({
            "text":             c["text"],
            "source_file":      m.get("source_file", ""),
            "category":         m.get("category", ""),
            "page_number":      m.get("page_number", ""),
            "doc_type":         m.get("doc_type", ""),
            "retrieval_method": c.get("retrieval_method", ""),
            "rerank_score":     round(c.get("rerank_score", 0.0), 4),
            "rrf_score":        round(c.get("rrf_score", 0.0), 5),
            "score":            round(c.get("score", 0.0), 3),
            "chunk_index":      m.get("chunk_index", 0),
            "total_pages":      m.get("total_pages", 0),
        })

    return {**state, "response": answer, "chunks": shaped}


# ------------------------------------------------------------------
# Graph
# ------------------------------------------------------------------

def build_doc_chat_graph(retriever: HybridRetriever, client: anthropic.Anthropic):
    def _retrieve(state): return retrieve_chunks(state, retriever)
    def _generate(state): return generate_response(state, client)

    graph = StateGraph(DocChatState)
    graph.add_node("retrieve_chunks", _retrieve)
    graph.add_node("generate_response", _generate)
    graph.set_entry_point("retrieve_chunks")
    graph.add_edge("retrieve_chunks", "generate_response")
    graph.add_edge("generate_response", END)
    return graph.compile()


# ------------------------------------------------------------------
# Service facade
# ------------------------------------------------------------------

class DocumentChatService:
    """Public API — wraps the LangGraph doc-chat graph."""

    def __init__(
        self,
        store: OpenSearchStore | None = None,
        retriever: HybridRetriever | None = None,
    ):
        self._store = store or OpenSearchStore()
        self._retriever = retriever or HybridRetriever(self._store)
        self._client = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
        )
        self._graph = build_doc_chat_graph(self._retriever, self._client)

    def chat(
        self,
        query: str,
        file_path: str,
        category: str,
        filename: str,
        conversation_history: list[dict] | None = None,
        n_chunks: int = 6,
    ) -> dict:
        initial: DocChatState = {
            "query": query,
            "file_path": file_path,
            "category": category,
            "filename": filename,
            "conversation_history": conversation_history or [],
            "n_chunks": n_chunks,
            "intent": "qa",
            "retrieved_chunks": [],
            "response": "",
            "chunks": [],
            "error": "",
        }
        result = self._graph.invoke(initial)
        return {
            "response": result.get("response", ""),
            "chunks":   result.get("chunks", []),
            "error":    result.get("error", ""),
        }
