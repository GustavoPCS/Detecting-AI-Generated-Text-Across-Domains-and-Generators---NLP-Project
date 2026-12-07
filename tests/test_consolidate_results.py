"""Regression checks for the final report against the committed predictions."""

from pathlib import Path
import unittest

import pandas as pd

from src.consolidate_results import CELL, consolidate, verify_run

RESULTS = Path(__file__).resolve().parents[1] / "results"


class ConsolidationTests(unittest.TestCase):
    def test_saved_results_reproduce_the_report(self):
        summary, overlap = consolidate(RESULTS)
        self.assertEqual(len(summary), 16)
        for _, rows in summary.groupby("detector", sort=False):
            self.assertEqual(list(rows.n_cells), [4, 12, 4, 12])
        roberta = summary.loc[summary.detector.eq("RoBERTa")]
        self.assertEqual(list(roberta.n_runs), [3, 3, 3, 3])
        self.assertAlmostEqual(roberta.iloc[1].macro_f1_mean, 0.6657, places=4)
        self.assertAlmostEqual(roberta.iloc[1].macro_f1_sd, 0.0332, places=4)
        self.assertEqual(list(overlap.n_shared_human), [20, 122, 85, 71])

    def test_rejects_missing_cell_and_misaligned_sources(self):
        folder = RESULTS / "tfidf"
        test = pd.read_csv(folder / "predictions_test.csv").query("method == 'tfidf_lr'")
        saved = pd.read_csv(folder / "metrics.csv").query("method == 'tfidf_lr'")
        with self.assertRaisesRegex(ValueError, "evaluation cells"):
            verify_run(test.query("domain != 'abstracts'"), saved, {}, {})
        first_cell = next(iter(test.groupby(CELL).groups))
        with self.assertRaisesRegex(ValueError, "Source IDs or labels differ"):
            verify_run(test, saved, {}, {first_cell: {("different-id", 0)}})


if __name__ == "__main__":
    unittest.main()
