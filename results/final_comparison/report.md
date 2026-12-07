# Final detector comparison

Macro-F1, equally weighted across evaluation cells.

| Evaluation condition | Cells per detector | TF-IDF LR | TF-IDF SVM | RoBERTa | Fast-DetectGPT |
|---|---:|---:|---:|---:|---:|
| Same domain and generator | 4 | 0.9852 | 0.9829 | 0.9952 ± 0.0021 | 0.9975 |
| Domain shift only | 12 | 0.5482 | 0.5661 | 0.6657 ± 0.0332 | 0.9941 |
| Generator shift only | 4 | 0.9218 | 0.9266 | 0.9225 ± 0.0065 | 0.9926 |
| Domain and generator shift | 12 | 0.5128 | 0.5182 | 0.6315 ± 0.0244 | 0.9846 |

Each cell specifies a source domain, test domain, and test generator. Mistral is the source generator. For Fast-DetectGPT, source domain refers to threshold calibration. RoBERTa reports mean ± sample SD across the cell-averaged results for seeds 42, 43, and 44.

The [comparison CSV](comparison.csv) also includes AUROC, human false-positive rate (FPR), and AI recall (TPR). Source IDs and labels match across detectors and seeds in every cell. Point estimates were recomputed from saved scores using validation-selected thresholds.

## Human test subsets

| Test domain | Mistral-side humans | Llama-side humans | Shared human source IDs |
|---|---:|---:|---:|
| Abstracts | 64 | 46 | 20 |
| News | 138 | 134 | 122 |
| Reddit | 99 | 85 | 85 |
| Reviews | 108 | 87 | 71 |

Generator-shift comparisons also change the human test subset, so differences can reflect both generator and sample composition.
