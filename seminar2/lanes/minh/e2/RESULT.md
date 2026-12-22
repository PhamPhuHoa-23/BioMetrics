# E2 result: full FSL versus the paper's Base model on the official code (2026-12-22)

**Verdict under `E2_PREREG.md`: no detectable difference** on either cross-domain set, the outcome expected in advance. Kernel `vkhoinguyen/bm-e2-base`, 6 of 6 runs finished (4,000 steps, exit code 0). Numbers: `summary.json`, `hter.json`; table: `TABLE.md`. The table title says "K3" because the aggregator is shared; the control here is `fsl_base`, so a positive difference means the three FSL parts help.

| Test set | fsl_base AUC | fsl_official AUC | Difference | Bootstrap 95 % CI | t 95 % CI |
|---|---:|---:|---:|---|---|
| Unidata/Axon | 0.432 ± 0.044 | 0.431 ± 0.047 | -0.001 | [-0.089, +0.080] | [-0.204, +0.201] |
| NUAA | 0.185 ± 0.047 | 0.149 ± 0.017 | -0.036 | [-0.087, +0.032] | [-0.189, +0.118] |

- In-domain is saturated: AUC 1.0000 for both, HTER 0.12 ± 0.09 % (base) and 0.22 ± 0.12 % (full).
- Both mean differences are inside the same-seed cross-kernel noise measured earlier (up to 0.093 and 0.085).
- Three seeds give wide intervals. A moderate effect in either direction cannot be excluded, and this is not evidence of equality.
- The setting differs from the paper's OCIM protocol (one synthetic source, not several real ones), so this does not contradict the paper's ablation.

## Noise floor, updated

This kernel adds a fourth run of the same `fsl_official` code and seeds (E1, K3, H3, E2). The largest same-seed AUC gap between kernels grows from 0.093 to **0.139** on Unidata/Axon (seed 2024: 0.341 in H3, 0.480 here) and from 0.085 to **0.097** on NUAA (seed 2023: 0.266 in K3, 0.169 here). Numbers: `replicate_gap.json` (computed with jq, same definition as `../replicate_gap.py`). The E3 rule keeps the floor it registered (0.093 and 0.085).

BPCER at APCER 5 % on the test split is 0.00 % for `fsl_base` in all three seeds (computed from `predictions.json.gz`; the same formula gives the published E1 value for `fsl_official`).
