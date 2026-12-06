"""Create a hardware-stratified computational-cost comparison from saved runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def roberta_rows(directory: Path, label: str) -> list[dict]:
    runtime = pd.read_csv(directory / "runtime.csv")
    hardware = json.loads((directory / "hardware.json").read_text(encoding="utf-8"))
    return [{
        "method": "RoBERTa-base", "configuration": label,
        "hardware": hardware["gpu_name"], "n_model_runs": len(runtime),
        "training_seconds_mean": runtime.train_seconds.mean(),
        "training_seconds_min": runtime.train_seconds.min(),
        "training_seconds_max": runtime.train_seconds.max(),
        "inference_ms_per_1000_mean": runtime.inference_ms_per_1000_texts.mean(),
        "inference_ms_per_1000_min": runtime.inference_ms_per_1000_texts.min(),
        "inference_ms_per_1000_max": runtime.inference_ms_per_1000_texts.max(),
        "peak_memory_gib_train": runtime.peak_gpu_memory_gib_train.max(),
        "peak_memory_gib_inference": runtime.peak_gpu_memory_gib_inference.max(),
        "notes": "Three epochs; batch size 16; max length 256. Times vary with training-domain size.",
    }]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tfidf-runtime", default="results/tfidf/runtime.csv")
    parser.add_argument("--roberta-t4-dir", default="results/roberta_seed42")
    parser.add_argument("--roberta-l4-dir", default="results/roberta_seeds43_44")
    parser.add_argument("--fast-costs", default="results/fast_detectgpt/reporting/computational_cost_summary.csv")
    parser.add_argument("--out", default="results/cost_comparison")
    args = parser.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows = []

    tfidf = pd.read_csv(args.tfidf_runtime)
    for method, group in tfidf.groupby("method", sort=True):
        rows.append({
            "method": method, "configuration": "primary TF-IDF baseline",
            "hardware": "not recorded (do not compare timing directly with GPU runs)",
            "n_model_runs": len(group), "training_seconds_mean": group.train_seconds.mean(),
            "training_seconds_min": group.train_seconds.min(), "training_seconds_max": group.train_seconds.max(),
            "inference_ms_per_1000_mean": group.infer_ms_per_1000_texts.mean(),
            "inference_ms_per_1000_min": group.infer_ms_per_1000_texts.min(),
            "inference_ms_per_1000_max": group.infer_ms_per_1000_texts.max(),
            "peak_memory_gib_train": pd.NA, "peak_memory_gib_inference": pd.NA,
            "notes": "CPU/GPU and peak-memory telemetry were not recorded for this baseline.",
        })

    rows.extend(roberta_rows(Path(args.roberta_t4_dir), "seed 42"))
    rows.extend(roberta_rows(Path(args.roberta_l4_dir), "seeds 43–44"))

    fast = pd.read_csv(args.fast_costs)
    load = fast.loc[fast.component.eq("model_load")].iloc[0]
    test = fast.loc[fast.component.eq("test_scoring_unique_conditions")].iloc[0]
    rows.append({
        "method": "Fast-DetectGPT analytic", "configuration": "single-model GPT-Neo-2.7B; no training",
        "hardware": test.gpu_name, "n_model_runs": 1, "training_seconds_mean": 0.0,
        "training_seconds_min": 0.0, "training_seconds_max": 0.0,
        "inference_ms_per_1000_mean": test.ms_per_1000_texts,
        "inference_ms_per_1000_min": test.ms_per_1000_texts,
        "inference_ms_per_1000_max": test.ms_per_1000_texts,
        "peak_memory_gib_train": pd.NA, "peak_memory_gib_inference": test.peak_gpu_memory_gib,
        "notes": f"One-time model load: {load.seconds:.1f} s; load peak memory: {load.peak_gpu_memory_gib:.2f} GiB.",
    })
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "cost_comparison.csv", index=False)

    report = """# Computational-cost comparison

## How to read this table

Training and inference time are descriptive measurements from the recorded
hardware; they are not hardware-normalized benchmarks. RoBERTa seed 42 ran on
a Tesla T4, whereas seeds 43–44 ran on an NVIDIA L4. The table keeps those
measurements separate. The TF-IDF baseline did not record processor type or
memory, so its timing should not be interpreted as a direct speed comparison
with the GPU experiments.

Fast-DetectGPT has no fine-tuning cost, but this does not make it inexpensive
at inference: each text requires a full forward pass through GPT-Neo-2.7B.
Its one-time model-load time is reported separately from per-text scoring.

## Reporting recommendation

Report training time alongside the number of epochs, batch size, maximum
sequence length, and training-set size. Report inference as milliseconds per
1,000 texts and peak allocated GPU memory. State the GPU model for every
neural/zero-shot row, do not average T4 and L4 timing, and mark unavailable
baseline memory/hardware as not recorded rather than estimating it.
"""
    (out / "cost_comparison_note.md").write_text(report, encoding="utf-8")
    print(summary.round(3).to_string(index=False))
    print(f"Wrote cost comparison to {out}")


if __name__ == "__main__":
    main()
