"""Save each run as predictions + metadata; compare runs on the same test messages."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .metrics import latency_summary, score, top_confusions, worst_classes

RESULTS = Path("results")


def save_run(
    name: str,
    test_idx: list[int],
    y_true: list[str],
    y_pred: list[str | None],
    labels: list[str],
    meta: dict | None = None,
    ms: list[float] | None = None,
    results_dir: Path = RESULTS,
) -> dict:
    """Write results/<name>/predictions.csv and metrics.json; return the metrics."""
    out = results_dir / name.replace(":", "_").replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"idx": test_idx, "label": y_true, "pred": y_pred}).to_csv(out / "predictions.csv", index=False)
    metrics = {
        "name": name,
        **score(y_true, y_pred, labels),
        **({"latency": latency_summary(ms)} if ms else {}),
        "top_confusions": top_confusions(y_true, y_pred),
        "worst_classes": worst_classes(y_true, y_pred, labels),
        **(meta or {}),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def load_runs(results_dir: Path = RESULTS) -> list[tuple[dict, pd.DataFrame]]:
    runs = []
    for mfile in sorted(results_dir.glob("*/metrics.json")):
        pfile = mfile.parent / "predictions.csv"
        if pfile.exists():
            preds = pd.read_csv(pfile, keep_default_na=False).replace({"pred": {"": None}})
            runs.append((json.loads(mfile.read_text()), preds))
    return runs


def comparison_table(labels: list[str], results_dir: Path = RESULTS) -> tuple[str, int]:
    """Markdown table scoring every run on the test messages that all runs share."""
    runs = [r for r in load_runs(results_dir) if not r[0].get("exclude_from_comparison")]
    if not runs:
        return "_no runs yet_", 0
    common = set.intersection(*(set(p["idx"]) for _, p in runs))
    rows = [
        "| Approach | Accuracy | Macro-F1 | Invalid | ms / message | Prompt tokens | Training |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for meta, preds in sorted(runs, key=lambda r: r[0]["name"]):
        sub = preds[preds["idx"].isin(common)]
        s = score(sub["label"].tolist(), sub["pred"].tolist(), labels)
        lat = meta.get("latency", {}).get("ms_mean")
        rows.append(
            f"| {meta['name']} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} | {s['invalid_rate']:.1%} | "
            f"{f'{lat:.1f}' if lat is not None else '-'} | "
            f"{meta.get('prompt_tokens_mean', '-')} | {meta.get('training', '-')} |"
        )
    return "\n".join(rows), len(common)
