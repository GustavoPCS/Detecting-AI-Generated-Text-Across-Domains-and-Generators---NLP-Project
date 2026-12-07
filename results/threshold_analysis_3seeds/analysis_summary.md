# Neural and zero-shot threshold analysis

## Method

For RoBERTa, every threshold rule was fit separately on each seed's validation
scores for the relevant training domain. Test metrics were first averaged
within a seed over the applicable domain/generator cells, then reported as the
mean and sample standard deviation across seeds 42, 43, and 44. Thus, the
reported standard deviation measures sensitivity to the RoBERTa random seed;
it is not a confidence interval over individual texts.

Fast-DetectGPT is deterministic in this experiment and has no fitted random
seed. Its table is therefore a mean across evaluation conditions, not a
mean ± SD across repeated model fits.

## RoBERTa findings

Using the validation maximum-macro-F1 threshold, RoBERTa is very strong
in-domain (macro-F1 0.9952 ± 0.0021) and remains strong under generator shift
(0.9225 ± 0.0065). Its performance drops much more sharply under domain shift
(0.6657 ± 0.0332) and combined domain-plus-generator shift
(0.6315 ± 0.0244). Although the corresponding mean AUROCs remain high
(0.9778 for domain shift and 0.9686 for combined shift), the frozen threshold
does not transfer reliably: combined-shift TPR is 0.4813 and FPR is 0.0770.

The 1%-FPR validation rule does not guarantee 1% FPR after distribution shift.
On combined shift its observed FPR is 0.1429 ± 0.0697. The median-midpoint
rule has higher combined-shift TPR (0.8427 ± 0.0345), but does so at an
unacceptably high FPR (0.4591 ± 0.0396). This trade-off shows that score
ranking is substantially more stable across domains than a single deployed
classification threshold.

## Fast-DetectGPT comparison

Fast-DetectGPT is far less sensitive to these threshold rules in this dataset.
With the maximum-macro-F1 threshold, it achieves mean macro-F1 0.9975
in-domain, 0.9926 on generator shift, 0.9941 on domain shift, and 0.9846 on
combined shift. The corresponding FPR is 0.0000 in every scenario. Its
near-perfect values should be interpreted together with the verification note:
this is the project's single-model analytic variant on greedy-decoded RAID
data, rather than the canonical two-model Fast-DetectGPT configuration.

## Files

- `roberta_threshold_summary_mean_std.csv`: paper-ready RoBERTa mean ± SD.
- `roberta_threshold_summary_by_seed.csv`: seed-level condition means.
- `roberta_threshold_rule_results_per_seed.csv`: every RoBERTa held-out cell.
- `fast_detectgpt_threshold_summary.csv`: zero-shot summary across conditions.
- `fast_detectgpt_threshold_rule_results.csv`: every Fast-DetectGPT held-out cell.
