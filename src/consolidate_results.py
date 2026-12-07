"""Verify saved detector evaluations and generate the final comparison tables."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import TRAIN_COLS, pick_thresholds
from src.metrics import evaluate_arrays

DOMAINS = ("abstracts", "news", "reddit", "reviews")
GENERATORS = ("mistral-chat", "llama-chat")
CELL = ["train_domain", "train_generator", "domain", "generator"]
EXPECTED = set(product(DOMAINS, GENERATORS[:1], DOMAINS, GENERATORS))
FIELDS = ["macro_f1", "auroc", "fpr", "tpr"]
CONDITIONS = {
    (False, False): "Same domain and generator",
    (True, False): "Domain shift only",
    (False, True): "Generator shift only",
    (True, True): "Domain and generator shift",
}
DETECTORS = {
    "TF-IDF LR": ("tfidf", "metrics.csv", ["tfidf_lr"]),
    "TF-IDF SVM": ("tfidf", "metrics.csv", ["tfidf_svm"]),
    "RoBERTa": (
        "roberta_3seeds", "metrics_per_seed.csv",
        [f"roberta_base_seed{seed}" for seed in (42, 43, 44)],
    ),
    "Fast-DetectGPT": ("fast_detectgpt", "metrics.csv", ["fast_detectgpt_analytic"]),
}


def verify_run(test, saved, thresholds, identities):
    """Check exact cell coverage, label alignment, and saved point estimates."""
    rows = saved.set_index(CELL, verify_integrity=True)
    groups = test.groupby(CELL, dropna=False)
    if set(groups.groups) != EXPECTED or set(rows.index) != EXPECTED:
        raise ValueError("Missing or unexpected evaluation cells")
    computed = []
    for key, cell in groups:
        pairs = set(zip(cell.source_id, cell.label))
        if (len(pairs) != len(cell) or cell.source_id.isna().any()
                or set(cell.label) != {0, 1} or not np.isfinite(cell.score).all()):
            raise ValueError(f"Invalid predictions in {key}")
        if identities.setdefault(key, pairs) != pairs:
            raise ValueError(f"Source IDs or labels differ between detectors in {key}")

        reference = rows.loc[key]
        selected = thresholds[(cell.method.iloc[0], *key[:2])]
        if not np.isclose(selected, reference.threshold, atol=1e-12, rtol=0):
            raise ValueError(f"Validation threshold differs from the saved threshold in {key}")
        metrics = evaluate_arrays(cell.label, cell.score, selected)
        if not np.allclose([metrics[field] for field in FIELDS],
                           reference[FIELDS].to_numpy(dtype=float), atol=1e-10, rtol=0):
            raise ValueError(f"Saved metrics disagree with the predictions in {key}")
        condition = CONDITIONS[key[0] != key[2], key[1] != key[3]]
        computed.append({
            **dict(zip(CELL, key)), "condition": condition,
            **{field: metrics[field] for field in FIELDS},
        })
    return pd.DataFrame(computed)


def consolidate(results):
    identities = {}
    summary = []
    for detector, (folder, filename, methods) in DETECTORS.items():
        path = results / folder
        test = pd.read_csv(path / "predictions_test.csv", float_precision="round_trip").query("split == 'test'")
        validation = pd.read_csv(path / "predictions_val.csv", float_precision="round_trip").query("split == 'val'")
        saved = pd.read_csv(path / filename).query("split == 'test'")
        thresholds = pick_thresholds(validation, TRAIN_COLS)
        runs = []
        for method in methods:
            run = verify_run(test.loc[test.method.eq(method)], saved.loc[saved.method.eq(method)],
                             thresholds, identities)
            runs.append(run.groupby("condition")[FIELDS].mean())
        per_run = pd.concat(runs).groupby(level=0)
        for condition in CONDITIONS.values():
            means = per_run.mean().loc[condition]
            spread = per_run.std().loc[condition]
            summary.append({
                "detector": detector, "condition": condition,
                "n_cells": int(run.condition.eq(condition).sum()), "n_runs": len(runs),
                **{f"{field}_mean": means[field] for field in FIELDS},
                **{f"{field}_sd": spread[field] for field in FIELDS},
            })

    subsets = []
    for domain in DOMAINS:
        human = [
            {source for source, label in identities[domain, GENERATORS[0], domain, generator] if label == 0}
            for generator in GENERATORS
        ]
        subsets.append(dict(domain=domain, n_mistral_human=len(human[0]),
                            n_llama_human=len(human[1]), n_shared_human=len(human[0] & human[1])))
    return pd.DataFrame(summary), pd.DataFrame(subsets)


def markdown(summary, subsets):
    lines = [
        "# Final detector comparison", "",
        "Macro-F1, equally weighted across evaluation cells.", "",
        "| Evaluation condition | Cells per detector | TF-IDF LR | TF-IDF SVM | RoBERTa | Fast-DetectGPT |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS.values():
        group = summary.loc[summary.condition.eq(condition)]
        scores = [
            f"{row.macro_f1_mean:.4f} ± {row.macro_f1_sd:.4f}" if row.n_runs > 1
            else f"{row.macro_f1_mean:.4f}" for row in group.itertuples()
        ]
        lines.append("| " + " | ".join([condition, str(group.n_cells.iloc[0]), *scores]) + " |")
    lines.extend([
        "", "Each cell specifies a source domain, test domain, and test generator. "
        "Mistral is the source generator. For Fast-DetectGPT, source domain refers to threshold calibration. "
        "RoBERTa reports mean ± sample SD across the cell-averaged results for seeds 42, 43, and 44.",
        "", "The [comparison CSV](comparison.csv) also includes AUROC, human false-positive rate (FPR), "
        "and AI recall (TPR). Source IDs and labels match across detectors and seeds in every cell. "
        "Point estimates were recomputed from saved scores using validation-selected thresholds.",
        "", "## Human test subsets", "",
        "| Test domain | Mistral-side humans | Llama-side humans | Shared human source IDs |",
        "|---|---:|---:|---:|",
    ])
    for row in subsets.itertuples():
        lines.append(f"| {row.domain.title()} | {row.n_mistral_human} | {row.n_llama_human} | {row.n_shared_human} |")
    lines.extend([
        "", "Generator-shift comparisons also change the human test subset, "
        "so differences can reflect both generator and sample composition.", "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/final_comparison"))
    args = parser.parse_args()

    summary, subsets = consolidate(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "comparison.csv", index=False, float_format="%.10f")
    subsets.to_csv(args.out / "human_subset_overlap.csv", index=False)
    (args.out / "report.md").write_text(markdown(summary, subsets), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
