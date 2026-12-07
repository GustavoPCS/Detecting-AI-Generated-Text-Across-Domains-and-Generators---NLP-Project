# Computational-cost comparison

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
