"""
LangGraph RAG chat agent powered by Anthropic Claude.

Graph:
  check_access → retrieve_documents → generate_response → END
                       ↓ (error)
                    error_end → END

Uses HybridRetriever (BM25 + dense → RRF → cross-encoder rerank).
Claude can call retrieve_documents as a tool for additional context.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Literal, TypedDict

import anthropic
from langgraph.graph import StateGraph, END

from src.config import ANTHROPIC_MODEL
from src.retrieval.vector_store import VectorStore
from src.retrieval.hybrid_retrieval import HybridRetriever

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# State
# ------------------------------------------------------------------

class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class ChatState(TypedDict):
    query: str
    allowed_categories: list[str]
    selected_categories: list[str]
    doc_type_filter: str | None
    conversation_history: list[Message]
    # Intermediate / output
    retrieved_chunks: list[dict]   # full chunk objects shown in UI
    response: str
    sources: list[dict]            # deduplicated source refs for citations
    error: str


# ------------------------------------------------------------------
# Tool definition for Claude
# ------------------------------------------------------------------

RETRIEVAL_TOOL = {
    "name": "retrieve_documents",
    "description": (
        "Search the ONG document knowledge base for relevant information. "
        "Use this when the provided context is insufficient and you need "
        "additional facts, contract terms, reports, or technical data."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Specific search query to find relevant document chunks",
            },
            "n_results": {
                "type": "integer",
                "description": "Chunks to retrieve (default 6, max 10)",
                "default": 6,
            },
        },
        "required": ["query"],
    },
}


# ------------------------------------------------------------------
# Node functions
# ------------------------------------------------------------------

def check_access(state: ChatState) -> ChatState:
    allowed = set(state["allowed_categories"])
    selected = set(state.get("selected_categories") or state["allowed_categories"])
    valid = sorted(selected & allowed)
    if not valid:
        return {
            **state,
            "error": "You do not have access to any of the selected categories.",
            "response": "Access denied: no authorized categories selected.",
        }
    return {**state, "selected_categories": valid, "error": ""}


def retrieve_documents(state: ChatState, retriever: HybridRetriever) -> ChatState:
    if state.get("error"):
        return state
    chunks = retriever.search(
        query=state["query"],
        categories=state["selected_categories"],
        n_results=8,
        doc_type_filter=state.get("doc_type_filter"),
    )
    return {**state, "retrieved_chunks": chunks}


def generate_response(
    state: ChatState,
    client: anthropic.Anthropic,
    retriever: HybridRetriever,
) -> ChatState:
    if state.get("error"):
        return state

    chunks = state.get("retrieved_chunks", [])

    def _format_context(retrieved: list[dict]) -> str:
        if not retrieved:
            return "No relevant documents found."
        parts = []
        for i, c in enumerate(retrieved, 1):
            m = c["metadata"]
            method = c.get("retrieval_method", "")
            rerank = c.get("rerank_score", "")
            parts.append(
                f"[Doc {i}] {m.get('source_file')} | p.{m.get('page_number')} | "
                f"category={m.get('category')} | type={m.get('doc_type')} | "
                f"method={method} | rerank={rerank}\n{c['text']}"
            )
        return "\n\n---\n\n".join(parts)

    system_prompt = (
        f"You are an expert analyst for an Oil & Natural Gas company.\n"
        f"Answer questions using the retrieved document context provided.\n"
        f"Be precise and cite documents by filename and page number.\n"
        f"If the context is insufficient, call retrieve_documents for more.\n"
        f"Active categories: {', '.join(state['selected_categories'])}"
    )

    history = list(state.get("conversation_history", []))
    context_text = _format_context(chunks)
    history.append({
        "role": "user",
        "content": (
            f"<retrieved_context>\n{context_text}\n</retrieved_context>\n\n"
            f"Question: {state['query']}"
        ),
    })

    all_chunks: list[dict] = list(chunks)
    max_tool_rounds = 3

    for _ in range(max_tool_rounds):
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=2048,
            system=system_prompt,
            tools=[RETRIEVAL_TOOL],
            messages=history,
        )

        if response.stop_reason == "tool_use":
            tool_results = []
            for block in response.content:
                if block.type == "tool_use" and block.name == "retrieve_documents":
                    tool_query = block.input.get("query", state["query"])
                    n = min(int(block.input.get("n_results", 6)), 10)
                    new_chunks = retriever.search(
                        query=tool_query,
                        categories=state["selected_categories"],
                        n_results=n,
                        doc_type_filter=state.get("doc_type_filter"),
                    )
                    all_chunks.extend(new_chunks)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": _format_context(new_chunks),
                    })
            history.append({"role": "assistant", "content": response.content})
            history.append({"role": "user", "content": tool_results})
        else:
            final_text = "\n".join(
                b.text for b in response.content if hasattr(b, "text")
            )

            # Deduplicate chunks for sources list (citations)
            seen: set[tuple] = set()
            unique_sources: list[dict] = []
            for c in all_chunks:
                key = (c["metadata"].get("file_path", ""), c["metadata"].get("page_number", 0))
                if key not in seen:
                    seen.add(key)
                    unique_sources.append({
                        "file": c["metadata"].get("source_file", ""),
                        "category": c["metadata"].get("category", ""),
                        "page": c["metadata"].get("page_number", ""),
                        "doc_type": c["metadata"].get("doc_type", ""),
                        "score": round(c.get("score", 0.0), 3),
                        "retrieval_method": c.get("retrieval_method", ""),
                        "rerank_score": round(c.get("rerank_score", 0.0), 4),
                        "rrf_score": round(c.get("rrf_score", 0.0), 5),
                    })

            # Full chunks for the UI evidence panel
            full_chunks = []
            seen_keys: set[tuple] = set()
            for c in all_chunks:
                key = (c["metadata"].get("file_path", ""), c["metadata"].get("page_number", 0), c["text"][:40])
                if key not in seen_keys:
                    seen_keys.add(key)
                    full_chunks.append({
                        "text": c["text"],
                        "source_file": c["metadata"].get("source_file", ""),
                        "category": c["metadata"].get("category", ""),
                        "page_number": c["metadata"].get("page_number", ""),
                        "doc_type": c["metadata"].get("doc_type", ""),
                        "retrieval_method": c.get("retrieval_method", ""),
                        "rerank_score": round(c.get("rerank_score", 0.0), 4),
                        "rrf_score": round(c.get("rrf_score", 0.0), 5),
                        "score": round(c.get("score", 0.0), 3),
                        "chunk_index": c["metadata"].get("chunk_index", 0),
                        "total_pages": c["metadata"].get("total_pages", 0),
                    })

            return {
                **state,
                "response": final_text,
                "sources": unique_sources,
                "retrieved_chunks": full_chunks,
            }

    return {
        **state,
        "response": "I was unable to find sufficient information to answer your question.",
        "sources": [],
    }


# ------------------------------------------------------------------
# Graph builder
# ------------------------------------------------------------------

def build_chat_graph(store: VectorStore | None = None):
    _store = store or VectorStore()
    _retriever = HybridRetriever(_store)
    _client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def _check(state):    return check_access(state)
    def _retrieve(state): return retrieve_documents(state, _retriever)
    def _generate(state): return generate_response(state, _client, _retriever)

    def route_after_check(state):
        return "error_end" if state.get("error") else "retrieve_documents"

    graph = StateGraph(ChatState)
    graph.add_node("check_access", _check)
    graph.add_node("retrieve_documents", _retrieve)
    graph.add_node("generate_response", _generate)
    graph.add_node("error_end", lambda s: s)

    graph.set_entry_point("check_access")
    graph.add_conditional_edges("check_access", route_after_check, {
        "retrieve_documents": "retrieve_documents",
        "error_end": "error_end",
    })
    graph.add_edge("retrieve_documents", "generate_response")
    graph.add_edge("generate_response", END)
    graph.add_edge("error_end", END)

    return graph.compile()


class ChatAgent:
    def __init__(self, store: VectorStore | None = None):
        self._store = store or VectorStore()
        self._graph = build_chat_graph(self._store)

    def chat(
        self,
        query: str,
        allowed_categories: list[str],
        selected_categories: list[str] | None = None,
        doc_type_filter: str | None = None,
        conversation_history: list[Message] | None = None,
    ) -> dict:
        initial: ChatState = {
            "query": query,
            "allowed_categories": allowed_categories,
            "selected_categories": selected_categories or allowed_categories,
            "doc_type_filter": doc_type_filter,
            "conversation_history": conversation_history or [],
            "retrieved_chunks": [],
            "response": "",
            "sources": [],
            "error": "",
        }
        result = self._graph.invoke(initial)
        return {
            "response": result["response"],
            "chunks": result.get("retrieved_chunks", []),   # full chunk objects for UI
            "sources": result.get("sources", []),
            "error": result.get("error", ""),
        }
