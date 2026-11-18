# NUAA ablation and K=4 completion (registered 2026-11-18, before any run)

Same protocol as `../nuaa_seeds_20261113/` (official NUAA split, 3000 steps, eval every 250, ResNet-18 init, CPU
kernels, one seed per kernel). Only the listed knob changes.

## Arms

| Arm | Change from released FSL | Seeds |
|---|---|---|
| `fslnolf` | `lambda_lf: 0` (frequency reconstruction loss removed; DFM, triplet, decoder forward unchanged) | 2022 to 2029 |
| `fslk4` | `mc_steps: 4` (supplementary value) | 2025 to 2029, added to the existing 2022 to 2024 |

## Questions and decision rules

Primary metric: final-step HTER (step 3000). Secondary: code-rule HTER (eval with max AUC minus HTER on the test set,
optimistic). Paired by seed against the released FSL (`fsl`, 8 seeds, same seeds), reported as the mean paired
difference with a 95% bootstrap interval over seeds (4,000 resamples, seed 0).

- **A1, does the frequency loss matter on NUAA?** Effect claimed only if the interval of `fslnolf` minus `fsl` lies
  entirely above 0 (removing the loss hurts) or entirely below 0 (it hurts to keep it). An interval covering 0 is
  reported as "no detectable effect at 8 seeds", not as "the loss is useless".
- **A2, K=4 versus K=3.** Same rule on `fslk4` minus `fsl` over 8 seeds.
- Every seed is reported, including collapses (final HTER above 20%). A kernel that fails for infrastructure reasons
  (timeout, quota) is rerun, not dropped; its absence is stated if it cannot be rerun.
- Numbers reach the slides only through `make_numbers.py` from the aggregated JSON.
