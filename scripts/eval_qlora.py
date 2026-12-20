"""Score a fine-tuned adapter on the Banking77 test set.

python scripts/eval_qlora.py --adapter outputs/qlora-qwen1.5b/adapter --name qlora:qwen2.5-1.5b:full
"""

from __future__ import annotations

import os

# Kaggle "T4 x2" sessions expose two GPUs; Trainer would wrap the 4-bit model in
# DataParallel, which copies it every step and is several times slower. Use one.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import json
from pathlib import Path

from intentlab.data import label_names, load_split, stratified_subset
from intentlab.prompting import parse_label
from intentlab.results import save_run
from intentlab.sft import generate_labels, load_finetuned, prompt_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base")
    ap.add_argument("--n", type=int, default=3080)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-4bit", action="store_true")
    args = ap.parse_args()

    adapter = Path(args.adapter)
    meta_file = adapter.parent / "train_meta.json"
    train_meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    base = args.base or train_meta.get("config", {}).get("base_model")
    if not base:
        raise SystemExit("pass --base (no train_meta.json next to the adapter)")

    train, test = load_split("train"), load_split("test")
    labels = label_names(train)
    subset = stratified_subset(test, args.n)
    test_idx = subset.index.tolist()
    texts = test.loc[test_idx, "text"].tolist()

    model, tok = load_finetuned(base, adapter, load_in_4bit=not args.no_4bit)
    raw, ms = generate_labels(model, tok, texts, batch_size=args.batch)
    parsed = [parse_label(r, labels) for r in raw]
    sample = texts[:200]
    prompt_tokens = sum(len(tok(prompt_text(tok, t), add_special_tokens=False)["input_ids"]) for t in sample) / len(
        sample
    )

    m = save_run(
        args.name,
        test_idx,
        test.loc[test_idx, "label"].tolist(),
        [p for p, _ in parsed],
        labels,
        meta={
            "approach": "finetuned",
            "base_model": base,
            "training": (
                f"{train_meta['train_examples']:,} msgs, {train_meta['train_minutes']} min on {train_meta['gpu']}"
                if train_meta
                else "-"
            ),
            "prompt_tokens_mean": round(prompt_tokens),
            "fuzzy_matched": sum(1 for p, exact in parsed if p and not exact),
            "batch_size": args.batch,
            "train_meta": {k: v for k, v in train_meta.items() if k != "config"},
        },
        ms=ms,
    )
    print(
        f"accuracy {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  invalid {m['invalid_rate']:.1%}  "
        f"{m['latency']['ms_mean']:.1f} ms/msg (batch {args.batch})"
    )


if __name__ == "__main__":
    main()
