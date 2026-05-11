"""
Bedrock Cohere embedder.

Calls cohere.embed-english-v3 via AWS Bedrock Runtime.
Cohere distinguishes between indexing and query embeddings via `input_type`:
  "search_document" — used when embedding text for storage/indexing
  "search_query"    — used when embedding the user's query at search time

Credentials are resolved from the environment in priority order:
  1. AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY (+ optional AWS_SESSION_TOKEN)
  2. EC2 instance profile / ECS task role / Lambda execution role
  3. ~/.aws/credentials

Batching: Bedrock's Cohere endpoint accepts up to 96 texts per request.
We split larger lists into chunks of 96 automatically.
"""
from __future__ import annotations

import json
import logging
from typing import Literal

import boto3

from opensearch_rag.config import AWS_REGION, BEDROCK_EMBEDDING_MODEL, EMBEDDING_DIMENSION

logger = logging.getLogger(__name__)

_MAX_BATCH = 96   # Bedrock Cohere hard limit per request


class BedrockCohereEmbedder:
    """Thin wrapper around Bedrock Runtime for Cohere embed-english-v3."""

    def __init__(
        self,
        model_id: str = BEDROCK_EMBEDDING_MODEL,
        region: str = AWS_REGION,
    ):
        self._model_id = model_id
        self._client = boto3.client("bedrock-runtime", region_name=region)
        self.dimension = EMBEDDING_DIMENSION

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document passages (for indexing)."""
        return self._embed_batched(texts, input_type="search_document")

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string (for search-time lookup)."""
        return self._embed_batched([text], input_type="search_query")[0]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _embed_batched(
        self,
        texts: list[str],
        input_type: Literal["search_document", "search_query"],
    ) -> list[list[float]]:
        results: list[list[float]] = []
        for i in range(0, len(texts), _MAX_BATCH):
            batch = texts[i : i + _MAX_BATCH]
            results.extend(self._embed_batch(batch, input_type))
        return results

    def _embed_batch(
        self,
        texts: list[str],
        input_type: Literal["search_document", "search_query"],
    ) -> list[list[float]]:
        body = json.dumps({"texts": texts, "input_type": input_type})
        try:
            response = self._client.invoke_model(
                modelId=self._model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
        except Exception as e:
            logger.error("Bedrock embedding call failed: %s", e)
            raise

        result = json.loads(response["body"].read())
        # Cohere Bedrock response: {"embeddings": [[...], ...], "response_type": ...}
        embeddings = result.get("embeddings", [])
        if len(embeddings) != len(texts):
            raise ValueError(
                f"Bedrock returned {len(embeddings)} embeddings for {len(texts)} texts"
            )
        return embeddings
