"""Audit and summarize the project's saved Fast-DetectGPT experiment.

This reports generator shift separately and accounts for the fact that the
same zero-shot scores are reused under four validation-calibrated thresholds.
It does not rerun the 2.7B checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def condition(frame: pd.DataFrame) -> pd.Series:
    return np.select(
        [
            frame.domain.eq(frame.train_domain) & frame.generator.eq(frame.train_generator),
            frame.domain.ne(frame.train_domain) & frame.generator.eq(frame.train_generator),
            frame.domain.eq(frame.train_domain) & frame.generator.ne(frame.train_generator),
        ],
        ["in_domain", "domain_shift", "generator_shift"],
        default="combined_shift",
    )


def weighted_cost(runtime: pd.DataFrame, phases: pd.Series, label: str) -> dict:
    rows = runtime.loc[phases].copy()
    total_n = int(rows.n_texts.sum())
    total_seconds = float(rows.seconds.sum())
    return {
        "component": label,
        "n_texts": total_n,
        "seconds": total_seconds,
        "ms_per_1000_texts": 1e6 * total_seconds / total_n,
        "peak_gpu_memory_gib": float(rows.peak_gpu_memory_gib.max()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/fast_detectgpt")
    parser.add_argument("--out", default="results/fast_detectgpt/reporting")
    args = parser.parse_args(argv)
    source, out = Path(args.input), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    val = pd.read_csv(source / "predictions_val.csv")
    test = pd.read_csv(source / "predictions_test.csv")
    metrics = pd.read_csv(source / "metrics.csv")
    runtime = pd.read_csv(source / "runtime.csv")
    hardware = json.loads((source / "hardware.json").read_text(encoding="utf-8"))
    attempts = json.loads((source / "load_attempts.json").read_text(encoding="utf-8"))

    # Test scores were computed once per (domain, generator), then copied for
    # each calibration-domain threshold.  Deduplicate before auditing scores or
    # counting inference cost.
    unique_keys = ["domain", "generator", "source_id", "label", "score"]
    unique_test = test.drop_duplicates(unique_keys).copy()
    separation = []
    for (domain, generator), group in unique_test.groupby(["domain", "generator"], sort=True):
        human = group.loc[group.label.eq(0), "score"]
        machine = group.loc[group.label.eq(1), "score"]
        separation.append({
            "domain": domain, "generator": generator, "n": len(group),
            "auroc": roc_auc_score(group.label, group.score),
            "human_score_max": human.max(), "machine_score_min": machine.min(),
            "margin_machine_min_minus_human_max": machine.min() - human.max(),
        })
    separation = pd.DataFrame(separation)
    separation.to_csv(out / "score_separation_by_test_condition.csv", index=False)

    metrics = metrics.copy()
    metrics["condition"] = condition(metrics)
    summary = (metrics.groupby("condition", as_index=False)
               .agg(n_conditions=("n", "size"), n_texts=("n", "sum"),
                    macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                    auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
                    tpr_mean=("tpr", "mean"), fpr_mean=("fpr", "mean"),
                    gap_macro_f1_mean=("gap_macro_f1", "mean")))
    summary.to_csv(out / "performance_by_condition.csv", index=False)
    generator_shift = metrics.loc[metrics.condition.eq("generator_shift")].copy()
    generator_shift.to_csv(out / "generator_shift_per_domain.csv", index=False)

    costs = []
    loaded = next((row for row in attempts if row.get("status") == "loaded"), None)
    if loaded:
        costs.append({"component": "model_load", "n_texts": 0, "seconds": loaded["load_seconds"],
                      "ms_per_1000_texts": np.nan,
                      "peak_gpu_memory_gib": loaded["peak_gpu_memory_gib_load"]})
    costs.append({"component": "training", "n_texts": 0, "seconds": 0.0,
                  "ms_per_1000_texts": np.nan, "peak_gpu_memory_gib": np.nan})
    costs.append(weighted_cost(runtime, runtime.phase.eq("validation"), "validation_calibration_scoring"))
    costs.append(weighted_cost(runtime, runtime.phase.str.startswith("test_"), "test_scoring_unique_conditions"))
    costs = pd.DataFrame(costs)
    costs["checkpoint"] = hardware.get("selected_checkpoint")
    costs["gpu_name"] = hardware.get("gpu_name")
    costs.to_csv(out / "computational_cost_summary.csv", index=False)

    pilot_path = source / "news_32_pilot" / "predictions.csv"
    pilot_match_rows, pilot_max_difference = 0, np.nan
    if pilot_path.is_file():
        pilot = pd.read_csv(pilot_path)
        compare = pilot.merge(
            test.loc[(test.train_domain == "news") & (test.domain == "news") &
                     (test.generator == "mistral-chat")],
            on=["source_id", "label", "domain", "generator", "split"], suffixes=("_pilot", "_full"),
        )
        pilot_match_rows = len(compare)
        if pilot_match_rows:
            pilot_max_difference = float((compare.score_pilot - compare.score_full).abs().max())
    audit = pd.DataFrame([{
        "validation_test_source_id_overlap": len(set(val.source_id) & set(test.source_id)),
        "unique_test_text_rows_scored": len(unique_test),
        "test_prediction_rows_after_threshold_reuse": len(test),
        "pilot_rows_reproduced_in_full_run": pilot_match_rows,
        "pilot_vs_full_max_abs_score_difference": pilot_max_difference,
        "minimum_class_separation_margin": separation.margin_machine_min_minus_human_max.min(),
        "configuration_note": "Single GPT-Neo checkpoint used as both scoring and reference model; analytic pilot variant.",
    }])
    audit.to_csv(out / "verification_audit.csv", index=False)
    print("Generator-shift mean macro-F1:", round(summary.loc[summary.condition.eq("generator_shift"), "macro_f1_mean"].iloc[0], 6))
    print("Wrote Fast-DetectGPT reporting to", out)


if __name__ == "__main__":
    main()
