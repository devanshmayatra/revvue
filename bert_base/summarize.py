"""Collect validation results; the held-out test set is not used for selection."""
import csv
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def main():
    directory = (PROJECT_DIR / "results/bert_base")
    rows = []
    for name in ("E1_base_last2_weighted", "E2_base_last4_weighted",
                 "E3_base_full_weighted", "E4_base_full_unweighted"):
        result = json.loads((directory / name / "evaluation.json").read_text())
        rows.append({"experiment": name, **result["validation_metrics"]})
    with (directory / "comparison.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in sorted(rows, key=lambda row: row["macro_f1"], reverse=True):
        print(f"{row['experiment']}: validation macro-F1={row['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
