"""
Run the search-on-document evaluation for a category.

Pipeline per golden item:
  1. Ensure the source document is indexed (OCR + chunk + embed).
  2. Hybrid retrieval (`HybridRetriever.search_in_document`) with
     n_results = max(ks).
  3. IR metrics — Hit@k, Precision@k, Recall@k, nDCG@k for each k.
     Ground-truth chunks are identified by substring/page match against
     the entire indexed chunk set for that file.
  4. (Optional, --judge) DeepEval LLM-judge metrics with Claude:
        - FaithfulnessMetric         (does the answer stay in retrieved context?)
        - AnswerRelevancyMetric      (does the answer address the question?)
        - ContextualRelevancyMetric  (is the retrieved context relevant?)
     The actual answer comes from the existing DocumentChatService so we
     evaluate the same code path users hit.

CLI:
    python -m src.evals.runner --category energy
    python -m src.evals.runner --category fee --judge --k 1 3 5 10
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import collection_name
from src.evals.dataset import GoldenItem, RESULTS_DIR, load_golden
from src.evals.metrics import (
    PerItemScores,
    aggregate,
    chunk_is_relevant,
    score_item,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Indexing helper — make sure golden items can actually be retrieved
# ------------------------------------------------------------------

def _ensure_indexed(file_path: str, category: str, store) -> None:
    """OCR + chunk + embed if the file isn't already in the vector store."""
    if store.document_already_indexed(file_path, category):
        return

    from src.ingestion.chunker import OCRChunker
    from src.ingestion.ocr_processor import OCRProcessor

    logger.info("Indexing %s into '%s' …", Path(file_path).name, category)
    ocr_result = OCRProcessor().process_file(file_path)
    chunks = OCRChunker().chunk(ocr_result, category=category)
    store.add_chunks(chunks, category)


def _count_relevant_in_doc(store, golden: GoldenItem) -> int:
    """How many indexed chunks of this file count as relevant for this question.

    Used as the denominator for Recall@k and IDCG@k. We pull every content
    chunk for the source file, then run the same `chunk_is_relevant` test
    used during scoring — this guarantees the metric is internally consistent.
    """
    try:
        col = store._client.get_collection(collection_name(golden.category))
        data = col.get(
            where={
                "$and": [
                    {"file_path":  golden.file_path},
                    {"chunk_type": "content"},
                ]
            },
            include=["documents", "metadatas"],
        )
    except Exception:
        return 0

    rel = 0
    for text, meta in zip(data["documents"], data["metadatas"]):
        if chunk_is_relevant({"text": text, "metadata": meta}, golden):
            rel += 1
    return rel


# ------------------------------------------------------------------
# DeepEval wiring (optional)
# ------------------------------------------------------------------

def _run_llm_judge(
    question: str,
    answer: str,
    retrieval_context: list[str],
    expected_answer: str,
    judge,
) -> dict[str, Any]:
    """Run DeepEval LLM-judge metrics with Claude as judge."""
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
    )
    from deepeval.test_case import LLMTestCase

    case = LLMTestCase(
        input=question,
        actual_output=answer,
        expected_output=expected_answer,
        retrieval_context=retrieval_context,
    )

    out: dict[str, Any] = {}
    for name, metric in (
        ("faithfulness",          FaithfulnessMetric(model=judge, threshold=0.7, include_reason=True)),
        ("answer_relevancy",      AnswerRelevancyMetric(model=judge, threshold=0.7, include_reason=True)),
        ("contextual_relevancy",  ContextualRelevancyMetric(model=judge, threshold=0.7, include_reason=True)),
    ):
        try:
            metric.measure(case)
            out[name] = {
                "score":   round(float(metric.score or 0.0), 4),
                "passed":  bool(metric.is_successful()),
                "reason":  getattr(metric, "reason", "") or "",
            }
        except Exception as e:
            logger.warning("LLM-judge metric %s failed: %s", name, e)
            out[name] = {"score": 0.0, "passed": False, "reason": f"error: {e}"}
    return out


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def run_category(
    category: str,
    ks: list[int],
    use_judge: bool,
) -> dict:
    from src.retrieval.hybrid_retrieval import HybridRetriever
    from src.retrieval.vector_store import VectorStore

    items = load_golden(category)
    print(f"Loaded {len(items)} golden items for '{category}'")

    store = VectorStore()
    retriever = HybridRetriever(store)

    judge = None
    chat = None
    if use_judge:
        from src.agents.doc_chat import DocumentChatService
        from src.evals.judge import ClaudeJudge
        judge = ClaudeJudge()
        chat = DocumentChatService(store=store, retriever=retriever)

    n_results = max(ks)
    per_item: list[PerItemScores] = []
    judge_results: list[dict] = []

    for idx, gi in enumerate(items, 1):
        print(f"[{idx}/{len(items)}] {gi.id} — {gi.question[:80]}")
        _ensure_indexed(gi.file_path, gi.category, store)

        retrieved = retriever.search_in_document(
            query=gi.question,
            file_path=gi.file_path,
            category=gi.category,
            n_results=n_results,
        )

        total_rel = _count_relevant_in_doc(store, gi)
        scores = score_item(retrieved, gi, total_rel, ks=ks)
        per_item.append(scores)

        # Print one-liner for fast feedback
        flat = "  ".join(f"{k}={v:.2f}" for k, v in scores.scores.items() if k.startswith(("hit@", "ndcg@")))
        print(f"  rels@top10 = {scores.rels[:10]}  total_rel={total_rel}  {flat}")

        if use_judge:
            res = chat.chat(
                query=gi.question,
                file_path=gi.file_path,
                category=gi.category,
                filename=gi.source_file,
                n_chunks=n_results,
            )
            answer = res.get("response", "")
            ctx = [c["text"] for c in (res.get("chunks") or [])]
            judge_scores = _run_llm_judge(
                question=gi.question,
                answer=answer,
                retrieval_context=ctx,
                expected_answer=gi.expected_answer,
                judge=judge,
            )
            judge_results.append({
                "item_id": gi.id,
                "question": gi.question,
                "expected_answer": gi.expected_answer,
                "actual_answer": answer,
                "judge": judge_scores,
            })
            print(
                "  judge → "
                + "  ".join(f"{k}={v['score']:.2f}" for k, v in judge_scores.items())
            )

    summary = {
        "category": category,
        "ks": ks,
        "n_items": len(items),
        "ir_metrics_macro_avg": aggregate(per_item),
        "per_item": [
            {
                "item_id": p.item_id,
                "question": p.question,
                "rels": p.rels,
                "total_relevant": p.total_relevant,
                "scores": {k: round(v, 4) for k, v in p.scores.items()},
            }
            for p in per_item
        ],
    }
    if use_judge:
        summary["llm_judge"] = {
            "model": judge.get_model_name() if judge else "",
            "macro_avg": _judge_macro_avg(judge_results),
            "per_item": judge_results,
        }
    return summary


def _judge_macro_avg(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0]["judge"].keys()
    return {
        k: round(sum(r["judge"][k]["score"] for r in rows) / len(rows), 4)
        for k in keys
    }


def _print_summary(summary: dict) -> None:
    print("\n" + "=" * 64)
    print(f"  Eval summary — category={summary['category']}  N={summary['n_items']}")
    print("=" * 64)
    ir = summary["ir_metrics_macro_avg"]
    width = max(len(k) for k in ir) if ir else 12
    for k in sorted(ir.keys(), key=lambda x: (x.split("@")[0], int(x.split("@")[1]))):
        print(f"  {k.ljust(width)}  {ir[k]:.4f}")
    if "llm_judge" in summary:
        print("  ----- LLM judge (Claude) -----")
        for k, v in summary["llm_judge"]["macro_avg"].items():
            print(f"  {k.ljust(width)}  {v:.4f}")


def _save_results(summary: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"{summary['category']}_{ts}.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return path


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run search-on-document evaluation.")
    parser.add_argument("--category", required=True)
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument(
        "--judge", action="store_true",
        help="Also run DeepEval LLM-judge metrics (Faithfulness, AnswerRelevancy, ContextualRelevancy)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.judge and not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: --judge requires ANTHROPIC_API_KEY.", file=sys.stderr)
        return 2

    t0 = time.time()
    summary = run_category(args.category, ks=args.k, use_judge=args.judge)
    summary["elapsed_seconds"] = round(time.time() - t0, 2)

    _print_summary(summary)
    out_path = _save_results(summary)
    print(f"\nResults written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
