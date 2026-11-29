"""Exploratory two-sided exact Wilcoxon signed-rank test on matched test-fold Macro-F1 scores (S1 Table)."""

import argparse
import json

import numpy as np
from scipy.stats import wilcoxon


EXPECTED_FOLDS = (0, 1, 2, 3, 4)


def load_fold_macro_f1(summary_path: str) -> dict:
    """Load test_fold -> macro_f1 (%) mapping, enforcing unique folds 0..4."""
    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    fold_map = {}
    seen_folds = []
    for r in data["fold_results"]:
        tf = int(r["test_fold"])
        seen_folds.append(tf)
        if tf in fold_map:
            raise ValueError(f"Duplicate test_fold {tf} in {summary_path}")
        fold_map[tf] = float(r["macro_f1"]) * 100.0

    if tuple(sorted(fold_map)) != EXPECTED_FOLDS or len(seen_folds) != len(EXPECTED_FOLDS):
        raise ValueError(
            f"Expected each of test_fold 0..4 exactly once in {summary_path}, got {seen_folds}"
        )
    return fold_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Wilcoxon test on matched outer test folds.")
    parser.add_argument("--proposed", type=str, required=True, help="Path to proposed model summary.json.")
    parser.add_argument("--baseline", type=str, required=True, help="Path to SMOTE baseline summary.json.")
    args = parser.parse_args()

    prop_map = load_fold_macro_f1(args.proposed)
    base_map = load_fold_macro_f1(args.baseline)
    folds = sorted(set(prop_map) & set(base_map))
    if len(folds) != 5:
        raise ValueError(f"Expected 5 matched test folds, got {folds}")

    prop = np.array([prop_map[k] for k in folds], dtype=np.float64)
    base = np.array([base_map[k] for k in folds], dtype=np.float64)
    diff = prop - base

    for k, p_val, b_val, d_val in zip(folds, prop, base, diff):
        print(f"Test fold {k}: Proposed={p_val:.2f}% | Baseline={b_val:.2f}% | Diff={d_val:+.2f} pp")

    res = wilcoxon(prop, base, alternative="two-sided", method="exact")
    print(f"\nMean difference: {diff.mean():+.2f} pp")
    print(f"Two-sided exact Wilcoxon signed-rank test: W = {res.statistic:.1f}, p = {res.pvalue:.4f}")


if __name__ == "__main__":
    main()
