"""Consolidate independent RoBERTa seed runs and report mean +/- SD.

Run seeds in separate output folders so prior artifacts are never overwritten,
then use this module to create a single three-seed result directory:

    python -m src.aggregate_roberta_seeds \
        --input-dirs results/roberta_seed42 results/roberta_seeds43_44 \
        --out results/roberta_3seeds --expected-seeds 42 43 44

Thresholds are selected independently within each seed from that seed's
validation scores.  The summary is an unweighted mean and sample standard
deviation (ddof=1) across seed-level held-out metrics; it never pools texts
from different fitted models before computing a metric.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import evaluate as E


PREDICTION_FILES = ("predictions_val.csv", "predictions_test.csv")


def _read_and_validate(input_dirs: list[Path], filename: str) -> pd.DataFrame:
    frames = []
    for directory in input_dirs:
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}")
        frames.append(pd.read_csv(path))
    combined = pd.concat(frames, ignore_index=True)
    # A source document deliberately has both a human row and a paired machine
    # row, so ``source_id`` is unique only in combination with the label.
    keys = ["method", "train_domain", "train_generator", "domain", "generator", "split", "source_id", "label"]
    duplicates = combined.duplicated(keys, keep=False)
    if duplicates.any():
        raise ValueError(
            f"{filename} contains duplicate prediction rows. "
            "Use non-overlapping seed directories."
        )
    return combined


def _seed_from_method(method: pd.Series) -> pd.Series:
    seed = method.str.extract(r"_seed(\d+)$", expand=False)
    if seed.isna().any():
        bad = method[seed.isna()].unique().tolist()
        raise ValueError(f"Could not read seed from method values: {bad}")
    return seed.astype(int)


def summarize_seed_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Return seed-level mean and sample SD for every held-out condition."""
    metrics = metrics.copy()
    metrics["seed"] = _seed_from_method(metrics["method"])
    identifiers = ["train_domain", "train_generator", "domain", "generator", "split"]
    numeric = [
        "accuracy", "macro_f1", "auroc", "tpr", "fpr", "tpr_at_target_fpr",
        "gap_macro_f1", "threshold",
    ]
    available = [column for column in numeric if column in metrics]
    grouped = metrics.groupby(identifiers, as_index=False, dropna=False)
    summary = grouped.agg(
        n_seeds=("seed", "nunique"),
        **{f"{column}_mean": (column, "mean") for column in available},
        **{f"{column}_std": (column, "std") for column in available},
    )
    return summary.sort_values(identifiers).reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dirs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-seeds", type=int, nargs="+", default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)

    input_dirs = [Path(value) for value in args.input_dirs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    val, test = (_read_and_validate(input_dirs, name) for name in PREDICTION_FILES)
    observed = sorted(set(_seed_from_method(test["method"])))
    if args.expected_seeds is not None and observed != sorted(args.expected_seeds):
        raise ValueError(f"Expected seeds {sorted(args.expected_seeds)}, found {observed}")

    # `method` includes the seed, so evaluate.run selects a validation threshold
    # and computes all held-out metrics separately for each fitted model.
    per_seed = E.run(test, val, n_boot=args.n_boot, seed=42)
    per_seed["seed"] = _seed_from_method(per_seed["method"])
    summary = summarize_seed_metrics(per_seed)
    val.to_csv(out / "predictions_val.csv", index=False)
    test.to_csv(out / "predictions_test.csv", index=False)
    per_seed.to_csv(out / "metrics_per_seed.csv", index=False)
    summary.to_csv(out / "metrics_mean_std.csv", index=False)

    runtime_files = [directory / "runtime.csv" for directory in input_dirs]
    if all(path.is_file() for path in runtime_files):
        runtime = pd.concat([pd.read_csv(path) for path in runtime_files], ignore_index=True)
        runtime.to_csv(out / "runtime_per_seed.csv", index=False)
        cost_fields = ["train_seconds", "inference_ms_per_1000_texts", "peak_gpu_memory_gib_train", "peak_gpu_memory_gib_inference"]
        costs = (runtime.groupby(["train_domain", "train_generator"], as_index=False)
                 .agg(n_seeds=("seed", "nunique"),
                      **{f"{field}_mean": (field, "mean") for field in cost_fields},
                      **{f"{field}_std": (field, "std") for field in cost_fields}))
        costs.to_csv(out / "runtime_mean_std.csv", index=False)

    print(f"Consolidated seeds: {observed}")
    print(summary[["train_domain", "domain", "generator", "n_seeds", "macro_f1_mean", "macro_f1_std", "auroc_mean", "auroc_std"]].round(4).to_string(index=False))
    print(f"Wrote consolidated results to {out}")


if __name__ == "__main__":
    main()
