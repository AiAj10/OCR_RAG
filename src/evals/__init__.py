"""
Evaluation harness for the search-on-document feature.

Three things are measured:

  1. Retrieval IR metrics — Hit@k, Recall@k, Precision@k, nDCG@k. These
     measure whether the chunker + dense + BM25 + RRF + cross-encoder
     pipeline surfaces the chunks that actually contain the answer. They
     test the *chunking strategy*, *retrieval*, and *reranking* together.
  2. LLM-judge metrics (DeepEval, Claude as judge) — Faithfulness,
     AnswerRelevancy, ContextualRelevancy. These measure end-to-end
     answer quality given the retrieved context.
  3. A golden dataset of (question, expected_answer, source_file,
     supporting_pages, supporting_substring) tuples auto-generated from
     each PDF by Claude — 10 per category.

Public entry points:
  python -m src.evals.generate_golden --category energy --n 10
  python -m src.evals.runner            --category energy
"""
