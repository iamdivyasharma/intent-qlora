"""Scoring shared by every approach, so the comparison is like for like."""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def score(y_true: list[str], y_pred: list[str | None], labels: list[str]) -> dict:
    """Accuracy and macro-F1. A prediction outside the label set counts as wrong."""
    valid = set(labels)
    pred = [p if p in valid else "__invalid__" for p in y_pred]
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        "invalid_rate": float(np.mean([p == "__invalid__" for p in pred])),
    }


def top_confusions(y_true: list[str], y_pred: list[str | None], k: int = 10) -> list[dict]:
    pairs = Counter((t, p) for t, p in zip(y_true, y_pred, strict=True) if t != p)
    return [{"true": t, "pred": p, "count": c} for (t, p), c in pairs.most_common(k)]


def worst_classes(y_true: list[str], y_pred: list[str | None], labels: list[str], k: int = 10) -> list[dict]:
    pred = [p if p in set(labels) else "__invalid__" for p in y_pred]
    f1s = f1_score(y_true, pred, labels=labels, average=None, zero_division=0)
    order = np.argsort(f1s)[:k]
    return [{"label": labels[i], "f1": float(f1s[i])} for i in order]


def latency_summary(ms: list[float]) -> dict:
    if not ms:
        return {}
    arr = np.asarray(ms, dtype=float)
    return {
        "ms_mean": float(arr.mean()),
        "ms_p50": float(np.percentile(arr, 50)),
        "ms_p95": float(np.percentile(arr, 95)),
    }
