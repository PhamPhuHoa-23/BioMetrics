# E3 result: the lite FSL keeps in-domain accuracy with 35 % fewer parameters (2026-12-22)

Kernel `vkhoinguyen/bm-e3-lite`, 6 of 6 runs finished (4,000 steps, exit code 0), patch applied four times as registered. Numbers: `summary.json`, `hter.json`, `slices.json`; table: `TABLE.md` (its words "removing hurts / helps" mean "lite harms / improves").

| Gate (`E3_PREREG.md`) | Result |
|---|---|
| G1, mechanism | met before the run (10 tests) |
| G2, in-domain non-inferiority | **PASS**: test AUC 100.00 (needs at least 99.90); HTER 0.09 ± 0.03 % against 0.15 ± 0.10 % for the control (allowed: control + 1.0 point) |
| G3, cross-domain | **no detectable difference** on both sets |

| Test set | fsl_lite AUC | fsl_official AUC | Difference | Bootstrap 95 % CI | t 95 % CI |
|---|---:|---:|---:|---|---|
| Unidata/Axon | 0.382 ± 0.043 | 0.428 ± 0.018 | -0.045 | [-0.102, +0.018] | [-0.169, +0.078] |
| NUAA | 0.186 ± 0.030 | 0.201 ± 0.012 | -0.015 | [-0.045, +0.030] | [-0.113, +0.084] |

Cost of one 256x256 image: 7.87 M parameters against 12.02 M (-35 %), 4.81 against 6.42 GFLOPs (-25 %).

## How to read it

- The claim is "cheaper at the same in-domain accuracy", not "better". The in-domain test is saturated, so G2 is an easy gate.
- Both cross-domain means are slightly negative and inside the registered noise floor (0.093 and 0.085). Three seeds cannot exclude a loss of up to about 0.10 on Unidata/Axon.
- The runs' own GPU timing is too noisy to use (median 4.7 to 9.6 ms for lite, 6.3 to 9.1 ms for the control, two jobs sharing the machine), so no GPU speed-up is claimed from it. A clean measurement on one T4 (batch 1, median of 1,000, `../latency/latency.json`) gives 5.68 ms for full FSL, 4.42 ms without decoders 2 and 3, 3.96 ms for the lite model (-30 %) and 3.55 ms for ResNet-18. The lite model there is our own implementation (`fsl_improved` in `seminar2/models/fsl_core.py`), with random weights; full FSL is the official code.
- The control here is a fifth run of `fsl_official`; the largest same-seed gap across kernels stays 0.139 and 0.097.
- The three changes were stacked, so nothing here shows that the spectral filter itself helps.
