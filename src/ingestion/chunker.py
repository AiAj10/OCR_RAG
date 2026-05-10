"""
Chunking strategy for OCR-parsed documents.

OCR output is inherently noisy (line breaks mid-sentence, inconsistent spacing,
column artifacts). This chunker:
  1. Cleans raw OCR text (collapses bad whitespace, repairs word-breaks)
  2. Splits at natural page boundaries first, then at paragraph breaks
  3. Falls back to fixed-size character windows with overlap
  4. Attaches rich metadata to every chunk so retrieval can surface provenance
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_SIZE
from src.ingestion.ocr_processor import OCRResult


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


class OCRChunker:
    """
    Two-phase chunker designed for OCR output.

    Phase 1 – page-level split: treat each PDF page as a logical unit.
    Phase 2 – within a page, split on paragraph breaks (double newlines) and
               then on sentences when a paragraph is still too large.
    Phase 3 – fixed sliding window for any text block that is still over the limit.
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        min_chunk_size: int = MIN_CHUNK_SIZE,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def chunk(
        self,
        ocr_result: OCRResult,
        category: str,
        doc_type: str = "",
        extra_metadata: dict | None = None,
    ) -> list[DocumentChunk]:
        file_name = Path(ocr_result.file_path).name
        base_meta = {
            "source_file": file_name,
            "file_path": ocr_result.file_path,
            "category": category,
            "doc_type": doc_type or self._infer_doc_type(file_name),
            "total_pages": ocr_result.total_pages,
            "chunk_type": "content",   # distinguishes from summary chunks
            **(extra_metadata or {}),
        }

        chunks: list[DocumentChunk] = []
        for page in ocr_result.pages:
            if not page.text.strip():
                continue
            cleaned = self._clean_ocr_text(page.text)
            page_meta = {
                **base_meta,
                "page_number": page.page_number,
                "ocr_confidence": round(page.confidence, 3),
            }
            page_chunks = self._split_text(cleaned)
            for idx, text in enumerate(page_chunks):
                if len(text) < self.min_chunk_size:
                    continue
                chunks.append(
                    DocumentChunk(
                        chunk_id=str(uuid.uuid4()),
                        text=text,
                        metadata={
                            **page_meta,
                            "chunk_index": idx,
                            "chunk_count_on_page": len(page_chunks),
                        },
                    )
                )

        return chunks

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _clean_ocr_text(self, text: str) -> str:
        # Fix hyphenated word-breaks at end of line (OCR artifact)
        text = re.sub(r"-\n(\w)", r"\1", text)
        # Collapse multiple spaces
        text = re.sub(r" {2,}", " ", text)
        # Normalize different dash/hyphen variants OCR tends to produce
        text = re.sub(r"[–—]", "-", text)
        # Remove form-feed characters
        text = text.replace("\f", "\n\n")
        # Collapse 3+ blank lines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _split_text(self, text: str) -> list[str]:
        # First try paragraph-level splits
        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]

        chunks: list[str] = []
        buffer = ""

        for para in paragraphs:
            if len(buffer) + len(para) + 2 <= self.chunk_size:
                buffer = f"{buffer}\n\n{para}".strip()
            else:
                if buffer:
                    chunks.append(buffer)
                # Para itself too big → sliding window
                if len(para) > self.chunk_size:
                    chunks.extend(self._sliding_window(para))
                    buffer = ""
                else:
                    # Start new buffer with overlap from previous
                    overlap_text = chunks[-1][-self.chunk_overlap:] if chunks else ""
                    buffer = f"{overlap_text} {para}".strip() if overlap_text else para

        if buffer:
            chunks.append(buffer)

        return chunks if chunks else [text]

    def _sliding_window(self, text: str) -> list[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            # Try to end on a sentence boundary
            last_period = max(chunk.rfind(". "), chunk.rfind(".\n"))
            if last_period > self.chunk_size // 2:
                end = start + last_period + 1
                chunk = text[start:end]
            chunks.append(chunk.strip())
            start = end - self.chunk_overlap
        return chunks

    @staticmethod
    def _infer_doc_type(file_name: str) -> str:
        name_lower = file_name.lower()
        keywords = {
            "lease": "lease",
            "contract": "contract",
            "report": "report",
            "location": "location",
            "layout": "layout",
            "log": "well_log",
            "cert": "certificate",
            "vari": "variance",
            "rec": "record",
            "odd": "operational_data",
        }
        for kw, doc_type in keywords.items():
            if kw in name_lower:
                return doc_type
        return "document"
