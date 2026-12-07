"""Threshold-rule analysis for three RoBERTa seeds and Fast-DetectGPT.

Each threshold is selected from validation predictions for the corresponding
fitted RoBERTa seed and training domain.  Test metrics are then calculated
separately by seed.  RoBERTa's final mean and sample SD are therefore across
three seed-level condition averages, rather than across pooled texts or cells.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import metrics as M


RULES = ("max_f1", "low_fpr_1pct", "midpoint_median")
TRAIN_COLS = ["method", "train_domain", "train_generator"]


def seed_from_method(method: str) -> int:
    match = re.search(r"_seed(\d+)$", method)
    if not match:
        raise ValueError(f"Expected a seed-suffixed RoBERTa method, got {method!r}")
    return int(match.group(1))


def scenario(row: pd.Series) -> str:
    if row.domain == row.train_domain and row.generator == row.train_generator:
        return "in_domain"
    if row.domain != row.train_domain and row.generator == row.train_generator:
        return "domain_shift"
    if row.domain == row.train_domain and row.generator != row.train_generator:
        return "generator_shift"
    return "combined_shift"


def thresholds_for(validation: pd.DataFrame) -> dict[str, float]:
    y, score = validation.label.to_numpy(), validation.score.to_numpy(float)
    return {
        "max_f1": M.threshold_max_macro_f1(y, score),
        "low_fpr_1pct": M.threshold_for_fpr(y, score, target=0.01),
        "midpoint_median": float((np.median(score[y == 0]) + np.median(score[y == 1])) / 2),
    }


def analyze(val: pd.DataFrame, test: pd.DataFrame, detector: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    threshold_rows, result_rows = [], []
    for identity, validation in val.groupby(TRAIN_COLS, sort=True):
        info = dict(zip(TRAIN_COLS, identity))
        matched = test.copy()
        for column, value in info.items():
            matched = matched.loc[matched[column].eq(value)]
        if matched.empty:
            raise ValueError(f"No test predictions for {info}")
        for rule, threshold in thresholds_for(validation).items():
            threshold_rows.append({"detector": detector, **info, "rule": rule, "threshold": threshold})
            for (domain, generator), cell in matched.groupby(["domain", "generator"], sort=True):
                values = M.evaluate_arrays(cell.label, cell.score, threshold, target_fpr=0.01)
                result_rows.append({"detector": detector, **info, "rule": rule,
                                    "domain": domain, "generator": generator, "n": len(cell), **values})
    results = pd.DataFrame(result_rows)
    results["scenario"] = results.apply(scenario, axis=1)
    # Include the threshold rule in the baseline identity.  The generic helper
    # does not know about this analysis-specific column and would otherwise
    # match every rule to all three in-domain rule rows.
    gap_keys = ["detector", "method", "train_domain", "train_generator", "rule"]
    baseline = results.loc[results.scenario.eq("in_domain"), gap_keys + ["macro_f1"]]
    baseline = baseline.rename(columns={"macro_f1": "macro_f1_in_domain"})
    results = results.merge(baseline, on=gap_keys, how="left", validate="many_to_one")
    results["gap_macro_f1"] = results["macro_f1_in_domain"] - results["macro_f1"]
    return pd.DataFrame(threshold_rows), results


def roberta_summaries(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = results.copy()
    table["seed"] = table.method.map(seed_from_method)
    fields = ["macro_f1", "auroc", "tpr", "fpr", "gap_macro_f1"]
    by_seed = (table.groupby(["seed", "rule", "scenario"], as_index=False)
               .agg(n_cells=("n", "size"), **{field: (field, "mean") for field in fields}))
    across = (by_seed.groupby(["rule", "scenario"], as_index=False)
              .agg(n_seeds=("seed", "nunique"), n_cells_per_seed=("n_cells", "first"),
                   **{f"{field}_mean": (field, "mean") for field in fields},
                   **{f"{field}_std": (field, "std") for field in fields}))
    return by_seed, across


def fast_summary(results: pd.DataFrame) -> pd.DataFrame:
    fields = ["macro_f1", "auroc", "tpr", "fpr", "gap_macro_f1"]
    return (results.groupby(["rule", "scenario"], as_index=False)
            .agg(n_conditions=("n", "size"), **{f"{field}_mean": (field, "mean") for field in fields},
                 **{f"{field}_std_across_conditions": (field, "std") for field in fields}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roberta-dir", default="results/roberta_3seeds")
    parser.add_argument("--fast-dir", default="results/fast_detectgpt")
    parser.add_argument("--out", default="results/threshold_analysis_3seeds")
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)
    roberta_dir, fast_dir, out = Path(args.roberta_dir), Path(args.fast_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r_thresholds, r_results = analyze(pd.read_csv(roberta_dir / "predictions_val.csv"),
                                      pd.read_csv(roberta_dir / "predictions_test.csv"), "RoBERTa")
    observed = sorted(set(r_results.method.map(seed_from_method)))
    if observed != sorted(args.expected_seeds):
        raise ValueError(f"Expected seeds {sorted(args.expected_seeds)}, found {observed}")
    f_thresholds, f_results = analyze(pd.read_csv(fast_dir / "predictions_val.csv"),
                                      pd.read_csv(fast_dir / "predictions_test.csv"), "Fast-DetectGPT")
    r_by_seed, r_across = roberta_summaries(r_results)
    r_thresholds.to_csv(out / "roberta_thresholds_by_rule.csv", index=False)
    r_results.to_csv(out / "roberta_threshold_rule_results_per_seed.csv", index=False)
    r_by_seed.to_csv(out / "roberta_threshold_summary_by_seed.csv", index=False)
    r_across.to_csv(out / "roberta_threshold_summary_mean_std.csv", index=False)
    f_thresholds.to_csv(out / "fast_detectgpt_thresholds_by_rule.csv", index=False)
    f_results.to_csv(out / "fast_detectgpt_threshold_rule_results.csv", index=False)
    fast_summary(f_results).to_csv(out / "fast_detectgpt_threshold_summary.csv", index=False)
    print("RoBERTa mean +/- SD across seeds")
    print(r_across.round(4).to_string(index=False))
    print(f"Wrote threshold analysis to {out}")


if __name__ == "__main__":
    main()
