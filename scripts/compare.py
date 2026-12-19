"""Build results/summary.md: every run scored on the same test messages, plus the data-efficiency curve."""

from __future__ import annotations

import json
from pathlib import Path

from intentlab.data import label_names, load_split
from intentlab.results import RESULTS, comparison_table


def main() -> None:
    labels = label_names(load_split("train"))
    table, n = comparison_table(labels)
    lines = [f"# Results\n\nAll runs scored on the same {n:,} Banking77 test messages.\n", table, ""]
    curve_file = RESULTS / "baseline_curve.json"
    if curve_file.exists():
        lines += [
            "## Data efficiency (TF-IDF baseline, full test set)\n",
            "| Examples per intent | Training messages | Accuracy | Macro-F1 |",
            "| --- | --- | --- | --- |",
        ]
        for r in json.loads(curve_file.read_text()):
            lines.append(f"| {r['per_class']} | {r['train_msgs']:,} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
    Path(RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
