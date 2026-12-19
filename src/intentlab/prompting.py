"""Prompted LLM classifier (no training), through any OpenAI-compatible server.

Works with Ollama on a laptop (OPENAI_BASE_URL=http://localhost:11434/v1) or a
hosted API. Two modes:
- zero: the prompt lists all 77 intents, no examples.
- knn:  also includes the k most similar labelled training messages, found with
        TF-IDF retrieval ("dynamic few-shot").
"""

from __future__ import annotations

import difflib
import json
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

SYSTEM = (
    "You classify online-banking customer messages into exactly one intent. "
    'Answer with JSON: {"intent": "<one intent from the list>"}. '
    "Use the intent name exactly as written."
)


def parse_label(text: str, labels: list[str]) -> tuple[str | None, bool]:
    """Return (label, exact). Tries JSON, then the raw string, then a close match."""
    raw = text.strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            raw = str(obj.get("intent", "")).strip()
    except (json.JSONDecodeError, TypeError):
        pass
    raw = raw.strip().strip('"').strip("'").strip("`").strip()
    if raw in labels:
        return raw, True
    norm = raw.lower().replace(" ", "_").replace("-", "_")
    if norm in labels:
        return norm, True
    close = difflib.get_close_matches(norm, labels, n=1, cutoff=0.8)
    return (close[0], False) if close else (None, False)


class Retriever:
    """Nearest labelled training messages by TF-IDF cosine similarity."""

    def __init__(self, texts: list[str], labels: list[str]):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform(texts)
        self.texts, self.labels = texts, labels

    def nearest(self, query: str, k: int) -> list[tuple[str, str]]:
        sims = (self.matrix @ self.vec.transform([query]).T).toarray().ravel()
        idx = np.argsort(-sims)[:k]
        return [(self.texts[i], self.labels[i]) for i in idx]


def build_messages(text: str, labels: list[str], examples: list[tuple[str, str]] | None = None) -> list[dict]:
    parts = ["Intents:\n" + "\n".join(labels)]
    if examples:
        shots = "\n".join(f"Message: {t}\nIntent: {lbl}" for t, lbl in examples)
        parts.append("Labelled examples of similar messages:\n" + shots)
    parts.append(f"Message: {text}\nReturn the JSON now.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


def response_format(labels: list[str]) -> dict:
    """JSON schema that restricts the answer to the label set (constrained decoding)."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "intent",
            "schema": {
                "type": "object",
                "properties": {"intent": {"type": "string", "enum": labels}},
                "required": ["intent"],
                "additionalProperties": False,
            },
        },
    }


@dataclass
class PromptClassifier:
    model: str
    labels: list[str]
    mode: str = "knn"
    k: int = 10
    constrained: bool = True
    retriever: Retriever | None = None
    client: object = None
    _schema_ok: bool = field(default=True, repr=False)

    def __post_init__(self):
        if self.mode not in {"zero", "knn"}:
            raise ValueError("mode must be 'zero' or 'knn'")
        if self.mode == "knn" and self.retriever is None:
            raise ValueError("knn mode needs a retriever")
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI()

    @property
    def name(self) -> str:
        shots = f"knn{self.k}" if self.mode == "knn" else "zero"
        return f"prompt:{self.model}:{shots}{'' if self.constrained else ':free'}"

    def _complete(self, messages: list[dict]) -> tuple[str, dict]:
        kwargs = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 40}
        if self.constrained and self._schema_ok:
            try:
                resp = self.client.chat.completions.create(**kwargs, response_format=response_format(self.labels))
            except Exception:  # noqa: BLE001 - server without json_schema support: fall back to parsing
                self._schema_ok = False
                resp = self.client.chat.completions.create(**kwargs)
        else:
            resp = self.client.chat.completions.create(**kwargs)
        usage = getattr(resp, "usage", None)
        tokens = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }
        return resp.choices[0].message.content or "", tokens

    def predict_one(self, text: str) -> dict:
        examples = self.retriever.nearest(text, self.k) if self.mode == "knn" else None
        start = time.perf_counter()
        try:
            raw, tokens = self._complete(build_messages(text, self.labels, examples))
            error = None
        except Exception as exc:  # noqa: BLE001 - keep going; the row is scored as invalid
            raw, tokens, error = "", {}, f"{type(exc).__name__}: {exc}"
        ms = (time.perf_counter() - start) * 1000
        label, exact = parse_label(raw, self.labels)
        return {"pred": label, "exact": exact, "raw": raw, "ms": ms, "error": error, **tokens}
