"""Prompted LLM (no training) on a stratified test subset, through an OpenAI-compatible server.

Ollama (Windows cmd):
    set OPENAI_BASE_URL=http://localhost:11434/v1
    set OPENAI_API_KEY=ollama
    set OPENAI_MODEL=qwen2.5:3b-instruct-q4_K_M
PowerShell: $env:OPENAI_BASE_URL="http://localhost:11434/v1" (same for the others)

    python scripts/run_prompting.py --mode knn --n 300
Re-running resumes where it stopped; --fresh starts over.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

from intentlab.data import label_names, load_split, stratified_subset
from intentlab.prompting import PromptClassifier, Retriever
from intentlab.results import save_run
from intentlab.runlog import append, load_done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero", "knn"], default="knn")
    ap.add_argument("--k", type=int, default=10, help="retrieved examples in knn mode")
    ap.add_argument("--n", type=int, default=300, help="stratified test messages (3080 = all)")
    ap.add_argument("--free", action="store_true", help="no JSON-schema constraint, parse free text")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    model = os.environ.get("OPENAI_MODEL")
    if not model or not os.environ.get("OPENAI_API_KEY"):
        sys.exit("Set OPENAI_API_KEY and OPENAI_MODEL first (see the top of this file for cmd and PowerShell).")

    train, test = load_split("train"), load_split("test")
    labels = label_names(train)
    subset = stratified_subset(test, args.n)
    test_idx = subset.index.tolist()

    retriever = Retriever(train["text"].tolist(), train["label"].tolist()) if args.mode == "knn" else None
    clf = PromptClassifier(
        model=model, labels=labels, mode=args.mode, k=args.k, constrained=not args.free, retriever=retriever
    )
    log = Path("results") / "logs" / f"{clf.name.replace(':', '_').replace('/', '_')}.jsonl"
    if args.fresh and log.exists():
        log.unlink()
    done = load_done(log)
    print(f"{clf.name}: {len(done)} done, {len(test_idx) - len(done)} to go")

    for i, idx in enumerate(test_idx, 1):
        if idx in done:
            continue
        row = {"idx": idx, "label": test.loc[idx, "label"], **clf.predict_one(test.loc[idx, "text"])}
        append(log, row)
        done[idx] = row
        if i % 10 == 0:
            acc = np.mean([r["pred"] == r["label"] for r in done.values()])
            print(f"  {i}/{len(test_idx)}  running accuracy {acc:.3f}  last {row['ms']:.0f} ms")

    rows = [done[i] for i in test_idx]
    tokens = [r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]
    m = save_run(
        clf.name,
        test_idx,
        [r["label"] for r in rows],
        [r["pred"] for r in rows],
        labels,
        meta={
            "approach": "prompted",
            "training": "none",
            "prompt_tokens_mean": round(float(np.mean(tokens))) if tokens else "-",
            "fuzzy_matched": sum(1 for r in rows if r["pred"] and not r["exact"]),
            "errors": sum(1 for r in rows if r.get("error")),
            "constrained": clf.constrained and clf._schema_ok,
        },
        ms=[r["ms"] for r in rows],
    )
    print(
        f"accuracy {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  invalid {m['invalid_rate']:.1%}  "
        f"{m['latency']['ms_mean']:.0f} ms/msg"
    )


if __name__ == "__main__":
    main()
