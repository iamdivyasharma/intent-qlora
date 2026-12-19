"""TF-IDF + logistic regression on the full training set, plus a data-efficiency curve."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from intentlab.baseline import make_baseline
from intentlab.data import label_names, load_split, per_class_sample
from intentlab.metrics import score
from intentlab.results import RESULTS, save_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", default="5,10,25,50,all", help="examples per intent for the data-efficiency curve")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    train, test = load_split("train"), load_split("test")
    labels = label_names(train)

    model = make_baseline()
    start = time.perf_counter()
    model.fit(train["text"], train["label"])
    fit_s = time.perf_counter() - start
    start = time.perf_counter()
    pred = model.predict(test["text"]).tolist()
    ms = (time.perf_counter() - start) * 1000 / len(test)
    m = save_run(
        "baseline:tfidf-logreg",
        test.index.tolist(),
        test["label"].tolist(),
        pred,
        labels,
        meta={"approach": "baseline", "training": f"{len(train):,} msgs, {fit_s:.0f}s CPU", "prompt_tokens_mean": "-"},
        ms=[ms] * len(test),
    )
    print(f"full train: accuracy {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  {ms:.2f} ms/msg")

    curve = []
    for tok in args.curve.split(","):
        k = None if tok == "all" else int(tok)
        accs, f1s = [], []
        for seed in range(args.seeds if k is not None else 1):
            sub = per_class_sample(train, k, seed=seed)
            clf = make_baseline().fit(sub["text"], sub["label"])
            s = score(test["label"].tolist(), clf.predict(test["text"]).tolist(), labels)
            accs.append(s["accuracy"])
            f1s.append(s["macro_f1"])
        row = {
            "per_class": tok,
            "train_msgs": len(per_class_sample(train, k)),
            "accuracy": sum(accs) / len(accs),
            "macro_f1": sum(f1s) / len(f1s),
            "seeds": len(accs),
        }
        curve.append(row)
        print(f"k={tok:>4}: n={row['train_msgs']:>5}  accuracy {row['accuracy']:.4f}  macro-F1 {row['macro_f1']:.4f}")
    Path(RESULTS).mkdir(exist_ok=True)
    (RESULTS / "baseline_curve.json").write_text(json.dumps(curve, indent=2))


if __name__ == "__main__":
    main()
