"""
Generate a golden eval dataset for a category by reading every PDF in
`data/<category>/` and asking Claude for impactful, answer-grounded
questions.

For each document we ask Claude for a small batch of items so questions
stay diverse across documents. We then take the first `--n` total. The
resulting JSON is saved to `evals/golden/<category>.json` for inspection
and manual editing before evals run.

CLI:
    python -m src.evals.generate_golden --category energy --n 10
    python -m src.evals.generate_golden --category fee    --n 10
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import uuid
from pathlib import Path

import anthropic

from src.config import ANTHROPIC_MODEL, DATA_DIR
from src.evals.dataset import GoldenItem, save_golden
from src.evals.judge import _extract_json
from src.ingestion.chunker import OCRChunker
from src.ingestion.ocr_processor import OCRProcessor

logger = logging.getLogger(__name__)

# Cap how much OCR text we send per doc — Claude doesn't need every page
# of a 60-page doc to produce good questions, and this keeps runtime/cost
# bounded.
MAX_TEXT_PER_DOC = 18_000

GEN_SYSTEM = (
    "You are a senior QA engineer building an evaluation dataset for a "
    "RAG system over Oil & Natural Gas documents. Your job is to write "
    "questions that test whether the RAG retrieves the *correct* chunks "
    "and answers grounded in the source.\n\n"
    "Rules for questions:\n"
    "  • Each question must have a precise, factual answer found verbatim "
    "(or near-verbatim) somewhere in the supplied document.\n"
    "  • Mix difficulty: ~30% easy (single fact lookup), ~50% medium "
    "(specific entity/identifier/date/amount), ~20% hard (synthesizing "
    "two facts on different pages, or a numeric comparison).\n"
    "  • Avoid trivia like 'how many pages does the document have'.\n"
    "  • Prefer questions about IDs, well numbers, parties, fees, dates, "
    "volumes, locations — the kind of thing a human user would actually "
    "ask.\n"
    "  • For each question record:\n"
    "      - question (string)\n"
    "      - expected_answer (short, factual)\n"
    "      - supporting_pages (list of integer page numbers from the doc)\n"
    "      - supporting_substrings (list of 1-3 short distinctive "
    "phrases — verbatim from the document — that uniquely identify the "
    "chunk(s) containing the answer; 5-30 words each)\n"
    "      - difficulty (easy | medium | hard)\n"
    "Return JSON only — a single object {\"items\": [...]}."
)


# ------------------------------------------------------------------
# Per-document generation
# ------------------------------------------------------------------

def _build_doc_prompt(filename: str, total_pages: int, pages_text: list[tuple[int, str]], n_per_doc: int) -> str:
    rendered = []
    running_chars = 0
    for page_num, text in pages_text:
        if not text.strip():
            continue
        block = f"--- Page {page_num} ---\n{text.strip()}\n"
        if running_chars + len(block) > MAX_TEXT_PER_DOC:
            remaining = MAX_TEXT_PER_DOC - running_chars
            if remaining > 200:
                rendered.append(block[:remaining] + "\n[... truncated ...]\n")
            break
        rendered.append(block)
        running_chars += len(block)

    body = "\n".join(rendered)
    return (
        f"Document filename: {filename}\n"
        f"Total pages: {total_pages}\n\n"
        f"<document_text>\n{body}\n</document_text>\n\n"
        f"Generate exactly {n_per_doc} evaluation questions following the rules. "
        f"Return JSON: {{\"items\": [{{...}}, ...]}}."
    )


def _ask_claude_for_questions(
    client: anthropic.Anthropic,
    filename: str,
    total_pages: int,
    pages_text: list[tuple[int, str]],
    n_per_doc: int,
) -> list[dict]:
    user = _build_doc_prompt(filename, total_pages, pages_text, n_per_doc)
    resp = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=2048,
        system=GEN_SYSTEM,
        messages=[{"role": "user", "content": user}],
    )
    text = "\n".join(b.text for b in resp.content if hasattr(b, "text")).strip()
    try:
        payload = json.loads(_extract_json(text))
    except json.JSONDecodeError as e:
        logger.warning("JSON parse failed for %s: %s\nRaw: %s", filename, e, text[:400])
        return []
    return payload.get("items") or []


# ------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------

def generate_for_category(category: str, n_total: int = 10) -> list[GoldenItem]:
    cat_dir = DATA_DIR / category
    if not cat_dir.exists():
        raise FileNotFoundError(f"No data folder for category '{category}': {cat_dir}")

    pdfs = sorted([p for p in cat_dir.iterdir() if p.suffix.lower() == ".pdf"])
    if not pdfs:
        raise RuntimeError(f"No PDFs found in {cat_dir}")

    # Spread N questions across documents; prioritize coverage
    n_per_doc = max(1, (n_total + len(pdfs) - 1) // len(pdfs))
    logger.info(
        "Category '%s': %d PDFs, ~%d questions per doc, target total %d",
        category, len(pdfs), n_per_doc, n_total,
    )

    ocr = OCRProcessor()
    chunker = OCRChunker()  # used only for `_clean_ocr_text`
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    all_items: list[GoldenItem] = []

    for pdf in pdfs:
        logger.info("OCR'ing %s …", pdf.name)
        result = ocr.process_file(pdf)
        pages_text = [
            (p.page_number, chunker._clean_ocr_text(p.text))
            for p in result.pages
            if p.text.strip()
        ]
        if not pages_text:
            logger.warning("No OCR text for %s — skipping", pdf.name)
            continue

        raw_items = _ask_claude_for_questions(
            client, pdf.name, result.total_pages, pages_text, n_per_doc,
        )
        logger.info("  → Claude returned %d questions for %s", len(raw_items), pdf.name)

        for raw in raw_items:
            try:
                item = GoldenItem(
                    id=f"{category}_{uuid.uuid4().hex[:8]}",
                    category=category,
                    source_file=pdf.name,
                    file_path=str(pdf.resolve()),
                    question=raw["question"].strip(),
                    expected_answer=str(raw["expected_answer"]).strip(),
                    supporting_pages=[int(p) for p in raw.get("supporting_pages", [])],
                    supporting_substrings=[
                        s.strip() for s in raw.get("supporting_substrings", []) if s and s.strip()
                    ],
                    difficulty=raw.get("difficulty", "medium"),
                    notes=raw.get("notes", ""),
                )
            except (KeyError, ValueError, TypeError) as e:
                logger.warning("Skipping malformed item from %s: %s\n%s", pdf.name, e, raw)
                continue
            all_items.append(item)

    # Trim to n_total preserving cross-document spread
    return all_items[:n_total]


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a golden eval dataset for a category.")
    parser.add_argument("--category", required=True, help="e.g. energy, fee")
    parser.add_argument("--n", type=int, default=10, help="Total questions in the dataset")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set in environment.", file=sys.stderr)
        return 2

    items = generate_for_category(args.category, n_total=args.n)
    if not items:
        print(f"No questions were generated for '{args.category}'.", file=sys.stderr)
        return 1

    path = save_golden(args.category, items)
    print(f"Wrote {len(items)} golden items → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
