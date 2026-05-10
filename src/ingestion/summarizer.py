"""
Document summarizer — used as a node in the ingestion LangGraph.

Generates a one-time summary at indexing time and stores it as a special
chunk in the same per-category collection with metadata.chunk_type='summary'.
This is non-fatal: if summarization fails the document is still fully usable
for chat — only the summary panel will be empty.

Storage rationale (chosen over JSON / SQLite / separate collection):
  * Co-located with the document data — auto-deletes via existing
    delete_document() when the source file is removed or re-indexed.
  * Single source of truth — the category collection knows everything
    about its documents.
  * The summary is itself embedded, so future cross-document features
    ("find me all drilling reports about Wolfcamp") can search summaries
    directly without scanning every chunk.
  * One filter clause excludes summaries from normal RAG retrieval.
"""
from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone

import anthropic

from src.config import ANTHROPIC_MODEL
from src.ingestion.chunker import DocumentChunk
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)

# How much content to feed Claude when summarizing.
# 30K chars ≈ 7-8K tokens; well under any model's input window
# and enough to capture the gist of even multi-page documents.
MAX_SUMMARY_INPUT_CHARS = 30_000

SUMMARY_SYSTEM = (
    "You are an expert document summarizer for an Oil & Natural Gas company. "
    "Produce a concise, structured summary of the supplied document excerpts.\n\n"
    "Format your summary in Markdown with these sections:\n"
    "**Document Type:** (e.g. lease, well log, drilling report, certificate, contract)\n"
    "**Purpose:** one sentence on what this document is for\n"
    "**Key Parties / Entities:** named operators, lessors, lessees, agencies\n"
    "**Critical Identifiers:** well IDs, permit numbers, lease numbers, locations\n"
    "**Important Dates / Amounts:** any dates, financial figures, volumes\n"
    "**Topics Covered:** 2-4 bullet points on main subject matter\n\n"
    "If a section has no information, write 'Not specified'. "
    "Keep the entire summary under 350 words. Be precise — do not invent details."
)


class DocumentSummarizer:
    """Generates and stores one-time document summaries."""

    def __init__(self, model: str = ANTHROPIC_MODEL):
        self._model = model
        self._client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def generate_and_store(
        self,
        chunks: list[DocumentChunk],
        store: VectorStore,
        category: str,
    ) -> tuple[str, str]:
        """
        Generate a summary for the document and persist it.

        Returns: (status, summary_text_or_error)
            status ∈ {"ok", "skipped", "error"}
        """
        if not chunks:
            return "skipped", "no chunks to summarize"

        first = chunks[0].metadata
        filename = first.get("source_file", "document")
        file_path = first.get("file_path", "")
        doc_type = first.get("doc_type", "")
        total_pages = first.get("total_pages", 0)

        # Build representative input — concatenate chunks until we hit the budget
        text_parts = []
        running_len = 0
        for c in chunks:
            if running_len + len(c.text) > MAX_SUMMARY_INPUT_CHARS:
                # Take the head of this chunk to fill remaining budget
                remaining = MAX_SUMMARY_INPUT_CHARS - running_len
                if remaining > 200:
                    text_parts.append(c.text[:remaining])
                break
            text_parts.append(c.text)
            running_len += len(c.text)

        document_excerpt = "\n\n".join(text_parts)

        # Call Claude
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=600,
                system=SUMMARY_SYSTEM,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Document filename: {filename}\n"
                        f"Total pages: {total_pages}\n\n"
                        f"<document_content>\n{document_excerpt}\n</document_content>\n\n"
                        f"Generate the structured summary now."
                    ),
                }],
            )
            summary = "\n".join(b.text for b in response.content if hasattr(b, "text")).strip()
        except Exception as e:
            logger.warning("Summary generation failed for %s: %s", filename, e)
            return "error", str(e)

        if not summary:
            return "error", "empty summary returned"

        # Persist as a special chunk
        summary_chunk = DocumentChunk(
            chunk_id=str(uuid.uuid4()),
            text=summary,
            metadata={
                "source_file":   filename,
                "file_path":     file_path,
                "category":      category,
                "doc_type":      doc_type,
                "total_pages":   total_pages,
                "chunk_type":    "summary",         # the discriminator
                "page_number":   0,                  # not page-specific
                "chunk_index":   -1,
                "generated_at":  datetime.now(timezone.utc).isoformat(),
                "summary_model": self._model,
            },
        )

        try:
            # Remove any prior summary for this file before inserting
            self._delete_existing_summary(store, file_path, category)
            store.add_chunks([summary_chunk], category)
        except Exception as e:
            logger.warning("Failed to store summary for %s: %s", filename, e)
            return "error", str(e)

        logger.info("Summary stored for %s (%d chars)", filename, len(summary))
        return "ok", summary

    @staticmethod
    def _delete_existing_summary(store: VectorStore, file_path: str, category: str) -> None:
        """Remove any prior summary chunk for this file (idempotent re-index)."""
        try:
            from src.config import collection_name
            col = store._client.get_collection(collection_name(category))
            res = col.get(where={
                "$and": [
                    {"file_path":  file_path},
                    {"chunk_type": "summary"},
                ]
            })
            ids = res.get("ids", [])
            if ids:
                col.delete(ids=ids)
        except Exception:
            pass
