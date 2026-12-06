"""Plot held-out TF-IDF score distributions under a frozen decision threshold."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import read_predictions
from src.metrics import evaluate_arrays


def plot_method(predictions, metrics, method, generator, sources, targets, output):
    fig, axes = plt.subplots(
        len(sources), len(targets), figsize=(3.35 * len(targets), 2.8 * len(sources)),
        squeeze=False, sharex="row", sharey=True, layout="constrained",
    )
    for source, row_axes in zip(sources, axes):
        scores = predictions.loc[predictions.train_domain.eq(source)]
        reference = metrics.loc[metrics.train_domain.eq(source)]
        thresholds = reference.threshold.unique()
        if len(thresholds) != 1 or not np.isfinite(thresholds[0]):
            raise ValueError(f"Expected one frozen threshold for {method} trained on {source}")
        threshold = thresholds[0]
        for target, ax in zip(targets, row_axes):
            cell = scores.loc[scores.domain.eq(target)]
            if set(cell.label) != {0, 1} or not np.isfinite(cell.score).all():
                raise ValueError(f"Invalid scores for {method}, {source} → {target}")
            for label, name, color in [(0, "Human", "#176587"), (1, "AI", "#bb4f22")]:
                values = np.sort(cell.loc[cell.label.eq(label), "score"].to_numpy())
                ax.ecdf(values, label=name, color=color, linewidth=2)
            ax.axvline(threshold, color="#303030", linestyle="--", label="Frozen threshold")
            result = evaluate_arrays(cell.label, cell.score, threshold)
            saved = reference.loc[reference.domain.eq(target)]
            fields = ["macro_f1", "auroc", "fpr", "tpr"]
            if len(saved) != 1 or not np.allclose(
                saved[fields].iloc[0].to_numpy(dtype=float), [result[key] for key in fields],
                rtol=0, atol=1e-9,
            ):
                raise ValueError(f"Saved metrics disagree for {method}, {source} → {target}")
            ax.set_title(
                f"{source.title()} → {target.title()}\n"
                f"AUROC {result['auroc']:.3f}  ·  Macro-F1 {result['macro_f1']:.3f}\n"
                f"Human FPR {result['fpr']:.1%}  ·  AI recall {result['tpr']:.1%}",
                fontsize=9,
            )
            ax.grid(axis="y", alpha=0.25)
        row_axes[0].set_ylabel("Cumulative fraction of texts")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.supxlabel("Classifier decision score (higher means more likely AI)")
    fig.suptitle(f"TF-IDF {method.removeprefix('tfidf_').upper()} · {generator} held-out texts")
    fig.savefig(output / f"{method}_threshold_shift.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("results/tfidf"))
    parser.add_argument("--out", type=Path, default=Path("results/tfidf_threshold_figures"))
    parser.add_argument("--sources", nargs="+", default=["abstracts", "news"])
    args = parser.parse_args()

    predictions = read_predictions(args.predictions / "predictions_test.csv")
    metrics = pd.read_csv(args.predictions / "metrics.csv").query("split == 'test'")
    generator = "mistral-chat"
    targets = sorted(predictions.domain.unique())
    args.out.mkdir(parents=True, exist_ok=True)
    for method in ("tfidf_lr", "tfidf_svm"):
        same_generator = "method == @method and train_generator == @generator and generator == @generator"
        plot_method(
            predictions.query(same_generator), metrics.query(same_generator),
            method, generator, args.sources, targets, args.out,
        )


if __name__ == "__main__":
    main()
