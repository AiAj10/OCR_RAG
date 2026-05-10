"""
Claude wrapper for DeepEval's `DeepEvalBaseLLM` interface.

DeepEval defaults to OpenAI; we override that so every LLM-judge metric
(Faithfulness, AnswerRelevancy, ContextualRelevancy, etc.) calls Claude.

Used by `runner.py`:

    judge = ClaudeJudge()
    metric = FaithfulnessMetric(model=judge, threshold=0.7)
    metric.measure(test_case)
"""
from __future__ import annotations

import json
import os
import re

import anthropic
from deepeval.models.base_model import DeepEvalBaseLLM
from pydantic import BaseModel

from src.config import ANTHROPIC_MODEL


class ClaudeJudge(DeepEvalBaseLLM):
    """Anthropic Claude as a DeepEval judge."""

    def __init__(self, model: str = ANTHROPIC_MODEL, max_tokens: int = 2048):
        self._model = model
        self._max_tokens = max_tokens
        self._client = anthropic.Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
        )

    # DeepEval interface -------------------------------------------------

    def load_model(self):
        return self._client

    def get_model_name(self) -> str:
        return f"anthropic:{self._model}"

    def generate(self, prompt: str, schema: type[BaseModel] | None = None):
        """Return either a string or, when `schema` is passed, a parsed pydantic instance.

        DeepEval calls `generate(prompt, schema=SomePydanticModel)` when it
        wants structured output. Claude doesn't have a native JSON mode the
        same way OpenAI does, so we ask for raw JSON and parse it.
        """
        text = self._call(prompt, schema)
        if schema is None:
            return text
        return _parse_json_into_schema(text, schema)

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None):
        # DeepEval expects an async variant; we run the sync client synchronously
        # since the Anthropic SDK is happy to be called from anywhere.
        return self.generate(prompt, schema)

    # Internal -----------------------------------------------------------

    def _call(self, prompt: str, schema: type[BaseModel] | None) -> str:
        system = (
            "You are an expert evaluator. Follow the user's instructions exactly. "
            "When asked to return JSON, return ONLY a single JSON object — no prose, "
            "no markdown fences."
        )
        if schema is not None:
            schema_hint = json.dumps(schema.model_json_schema(), indent=2)
            user_msg = (
                f"{prompt}\n\n"
                f"Respond with a single JSON object that conforms to this JSON Schema:\n"
                f"```json\n{schema_hint}\n```"
            )
        else:
            user_msg = prompt

        resp = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": user_msg}],
        )
        return "\n".join(b.text for b in resp.content if hasattr(b, "text")).strip()


# ------------------------------------------------------------------
# JSON-extraction helpers — robust to fenced blocks and stray prose.
# ------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _parse_json_into_schema(text: str, schema: type[BaseModel]) -> BaseModel:
    candidate = _extract_json(text)
    data = json.loads(candidate)
    return schema(**data)


def _extract_json(text: str) -> str:
    fenced = _FENCE_RE.search(text)
    if fenced:
        return fenced.group(1).strip()
    # Greedy trim to outermost braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text
