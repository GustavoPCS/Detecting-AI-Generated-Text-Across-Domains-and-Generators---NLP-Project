"""Generate paper and slide figures from the final detector comparison CSV."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from src.consolidate_results import CONDITIONS, DETECTORS

LABELS = ["Same domain\nand generator", "Domain shift\nonly",
          "Generator shift\nonly", "Domain and\ngenerator shift"]
COLORS = ["#366995", "#359b91", "#815a9c", "#d77b23"]


def plot_pair(summary, panels, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    x = np.arange(len(LABELS))
    width = 0.19
    conditions = list(CONDITIONS.values())
    counts = (summary.drop_duplicates("condition").set_index("condition")
              .loc[conditions, "n_cells"])
    labels = [f"{label}\n{count} cells" for label, count in zip(LABELS, counts)]
    for ax, (metric, title, ceiling) in zip(axes, panels):
        for index, (method, color) in enumerate(zip(DETECTORS, COLORS)):
            rows = summary.loc[summary.detector.eq(method)].set_index("condition").loc[conditions]
            ax.bar(x + (index - 1.5) * width, rows[f"{metric}_mean"], width,
                   yerr=rows[f"{metric}_sd"] if rows.n_runs.iloc[0] > 1 else None,
                   capsize=2, color=color, label=method)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylim(0, ceiling)
        if metric in {"fpr", "tpr"}:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
    # This orientation puts the caption outside each plot's data region.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel("Bars average evaluation cells equally. RoBERTa error bars show ±1 SD across three seeds.",
                  fontsize=9)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path,
                        default=Path("results/final_comparison/comparison.csv"))
    args = parser.parse_args()
    summary = pd.read_csv(args.comparison)
    out = args.comparison.parent
    plot_pair(summary, [("macro_f1", "Macro-F1", 1.05), ("auroc", "AUROC", 1.05)],
              out / "performance_by_condition.png")
    plot_pair(summary, [("fpr", "Human false-positive rate", 0.25),
                        ("tpr", "AI recall", 1.05)], out / "errors_by_condition.png")


if __name__ == "__main__":
    main()
