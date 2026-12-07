# Detecting AI-Generated Text Across Domains and Generators

CS 59300 NLP project, Purdue University Fort Wayne (Shreya Sagar, Gustavo Pereira Corsi da Silva).

This repository contains an NLP research project investigating how well AI-generated text detectors generalize when the text domain or generating model changes. Using controlled human-versus-machine datasets from scientific abstracts, news, reviews, and Reddit posts, the project evaluates classical TF–IDF classifiers, fine-tuned transformer detectors such as RoBERTa, and zero-shot methods including Fast-DetectGPT.

The evaluation emphasizes realistic distribution shifts: cross-domain transfer, generator shift from Mistral Chat to Llama Chat, and combined domain-and-generator shift. Experiments use fixed source-level train/validation/test splits, report macro-F1, AUROC, false-positive rate, confidence intervals, training and inference time, and GPU-memory use.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Tests
```bash
python -m pytest -q
python -m src.build_dataset build --synthetic --out data/processed_synth   # no download needed
```

## Data pipeline (PR 1)

**Source:** RAID (non-adversarial `train_none.csv`), domains `abstracts`, `news`, `reviews`, `reddit`. Generators: G1 = `mistral-chat`, G2 = `llama-chat`.

**Shared decoding setting:** greedy decoding, no repetition penalty (`--decoding greedy --rep-penalty no`). Chosen because it is deterministic and available for both generators in all four domains. Sampling is a candidate robustness check later.

**Build the dataset**
```bash
mkdir data\raw
curl.exe -L -o data\raw\train_none.csv https://dataset.raid-bench.xyz/train_none.csv
python -m src.build_dataset inspect --csv data\raw\train_none.csv
python -m src.build_dataset build --csv data\raw\train_none.csv --decoding greedy --rep-penalty no
```
Outputs in `data/processed/`: `dataset.csv` (git-ignored), `split_manifest.json`, `summary.csv`. The seed is fixed (42), so the splits are reproducible.

**Use it from code**
```python
from src.data import load_split
train = load_split("news", "mistral-chat", "train")  # text, label (0 human / 1 machine), source_id, ...
```

**Pipeline:** word cap 256, minimum 50 words, exact + prefix near-duplicate removal, up to 1,000 source documents per domain, 70/15/15 split by source document (a human text and all its generations stay in one partition), then human/machine balancing by word-count bin within each (domain, generator, split).

### Resulting size (texts per class; human count = machine count)

| Domain | Generator | Train | Val | Test |
|---|---|---|---|---|
| abstracts | mistral-chat | 342 | 77 | 64 |
| abstracts | llama-chat | 244 | 55 | 46 |
| news | mistral-chat | 646 | 133 | 138 |
| news | llama-chat | 617 | 133 | 134 |
| reddit | mistral-chat | 453 | 93 | 99 |
| reddit | llama-chat | 375 | 79 | 85 |
| reviews | mistral-chat | 423 | 90 | 108 |
| reviews | llama-chat | 463 | 90 | 87 |

Total: 10,148 rows.

### Known issues
- **Reviews:** RAID has only 943 non-adversarial reviews source documents, below our 1,000 target.
- **Abstracts attrition:** abstracts keep only about a third of their source documents after filtering. The cause is not yet diagnosed (candidates: 50-word minimum, deduplication, length matching).
- **Small test sets:** abstracts have only 46-64 human test texts per generator, so FPR resolution is about 2% and bootstrap CIs will be wide. Low-FPR results must report this.
- **Human texts differ by generator:** length matching is run separately per generator, so the human test set for G1 and G2 is not identical. Planned fix: one fixed human set per domain and split.
- **Near-duplicate detection** is prefix-based, not MinHash.
- Only greedy / no-repetition-penalty is built so far; the MAGE external check is not included yet.

## GPU initial results

Install the GPU dependencies in a CUDA environment (choose the matching PyTorch CUDA wheel if the standard install does not provide CUDA):

```bash
pip install -r requirements-gpu.txt
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30)"
```

Fine-tune one RoBERTa-base detector per domain on G1 (Mistral Chat). This evaluates both the in-generator condition and the required same-domain G1-to-G2 generator shift. Every run writes `hardware.json`, predictions, metrics, and `runtime.csv` with training time, inference milliseconds per 1,000 texts, and peak GPU memory.

```bash
# Initial one-seed results
python -m src.finetune_roberta --seeds 42 --out results/roberta_seed42

# Three-seed follow-up. Keep seed 42's existing artifacts intact, then add
# seeds 43 and 44 in a separate folder and consolidate the three runs.
python -m src.finetune_roberta --seeds 43 44 --out results/roberta_seeds43_44
python -m src.aggregate_roberta_seeds \
  --input-dirs results/roberta_seed42 results/roberta_seeds43_44 \
  --out results/roberta_3seeds --expected-seeds 42 43 44
```

### RoBERTa results and Google Colab

The initial one-seed RoBERTa experiment was run in a Google Colab GPU runtime. Its downloaded, reproducible result artifacts are stored in [`results/roberta_seed42/`](results/roberta_seed42/). The main files are:

| File | Contents |
|---|---|
| `metrics.csv` | Held-out performance for every training-domain, test-domain, and generator condition, including macro-F1, AUROC, false-positive rate, confidence intervals, and generalization gaps. |
| `runtime.csv` | Training time, inference time per 1,000 texts, and peak GPU memory for each fine-tuned model. |
| `hardware.json` | The Colab GPU and software environment recorded for reproducibility. |
| `predictions_val.csv` | Validation scores used to select the frozen classification threshold. |
| `predictions_test.csv` | Per-text held-out test scores used to compute the reported metrics. |

To reproduce these results in Colab, clone the repository's `Project_Update1` branch, select a GPU runtime, install `transformers`, `accelerate`, `pandas`, `numpy`, and `scikit-learn`, and run the one-seed command above. Colab stores outputs only for the lifetime of its runtime, so the result folder must be downloaded and copied back into `results/` before committing it to the repository.

Run the bounded Fast-DetectGPT feasibility check with the fixed `EleutherAI/gpt-neo-2.7B` checkpoint and FP16. The first command checks whether the model fits before scoring; the second scores a deterministic, balanced 32-text news test pilot and records AUROC and runtime telemetry. It uses the analytic discrepancy statistic and is explicitly labeled a pilot because the same checkpoint is used as scoring and reference model.

```bash
python -m src.fast_detectgpt_pilot --precision fp16 --memory-check-only
python -m src.fast_detectgpt_pilot --domain news --generator mistral-chat --split test --max-texts 32 --precision fp16
```

### Fast-DetectGPT analytic results

The completed experiment scores each unique held-out text once with
`EleutherAI/gpt-neo-2.7B` (FP16 on a Tesla T4), then freezes a threshold chosen
from the corresponding Mistral validation domain.  Although this is a
zero-shot detector, `train_domain` in its result files denotes the validation
domain used for threshold calibration, not model training.

| Held-out condition | Macro-F1 (mean across cells) | AUROC | TPR | FPR |
|---|---:|---:|---:|---:|
| In-domain | 0.9975 | 1.0000 | 0.9949 | 0.0000 |
| Generator shift (Mistral → Llama) | 0.9926 | 1.0000 | 0.9853 | 0.0000 |
| Domain shift | 0.9941 | 1.0000 | 0.9881 | 0.0000 |
| Combined shift | 0.9846 | 1.0000 | 0.9694 | 0.0000 |

The generator-shift result contains four domain-specific evaluations; Reddit
is the only non-perfect cell (macro-F1 0.9706; AUROC 0.9999).  Internal checks
found no validation/test source overlap, and the independent 32-text pilot
reproduced its corresponding full-run scores exactly.  These unusually high
scores are therefore consistent with the saved experiment, but must not be
overgeneralized: this is a single-checkpoint analytic variant that uses
GPT-Neo-2.7B as both scoring and reference model, not the original
two-model Fast-DetectGPT configuration.

It has no training phase.  On the Tesla T4, loading took 188.8 s and 5.06 GiB;
validation calibration scoring took 96,486 ms/1,000 texts and unique held-out
test scoring took 115,282 ms/1,000 texts at 5.31 GiB peak memory.  Recreate
the reporting from saved artifacts with:

```bash
python -m src.analyze_fast_detectgpt --input results/fast_detectgpt --out results/fast_detectgpt/reporting
```

### Three-seed neural threshold analysis

The threshold analysis below fits each rule on validation predictions only.
For RoBERTa, it fits and evaluates rules independently for seeds 42, 43, and
44, then reports the mean and sample standard deviation across seed-level
condition averages. Fast-DetectGPT is summarized separately because it is
deterministic in this experiment.

```bash
python -m src.analyze_thresholds_multiseed \
  --roberta-dir results/roberta_3seeds \
  --fast-dir results/fast_detectgpt \
  --out results/threshold_analysis_3seeds \
  --expected-seeds 42 43 44
```

### Cost comparison

Cost telemetry is summarized without pooling timing measurements from different
GPU types: RoBERTa seed 42 used a Tesla T4, while seeds 43–44 used an NVIDIA
L4. Fast-DetectGPT used a Tesla T4. The existing TF-IDF runtime files do not
record processor or memory information, so their timing is retained but marked
as not directly comparable with the GPU runs.

```bash
python -m src.analyze_cost_comparison --out results/cost_comparison
```

### Final detector comparison

Use the [final report](results/final_comparison/report.md) for the paper and
the [comparison CSV](results/final_comparison/comparison.csv) to reproduce
the figures. The aggregator checks matched source IDs and labels across
every detector and RoBERTa seed, reproduces the validation thresholds and
test point estimates, and reports human-subset overlap across generators.

```bash
python -m unittest discover -s tests -p test_consolidate_results.py
python -m src.consolidate_results
python -m pip install "matplotlib>=3.8"
python -m src.plot_final_comparison
```

- [Macro-F1 and AUROC](results/final_comparison/performance_by_condition.png)
- [Human false-positive rate and AI recall](results/final_comparison/errors_by_condition.png)
- [TF-IDF threshold score distributions](results/tfidf_threshold_figures)
- [Cost comparison and hardware caveats](results/cost_comparison/cost_comparison_note.md)

The cross-detector figures are also available as vector PDFs in
`results/final_comparison/` for the paper.
