# H3 result: SIM normalised per sample (2026-12-22)

State of play: all 6 runs finished (`vkhoinguyen/bm-h3-simps`, rev 030174b, two Tesla T4, 1.84 h wall, all exit code 0, 4,000 steps). G2 passes; G3 gives "no detectable difference" on both target sets. The change removes the batch dependence without hurting in-domain accuracy, but it does not make FSL generalise.

Pre-registration: `seminar2/lanes/minh/H3_PREREG.md`. Aggregated by `aggregate_h3.py` (pairing and bootstrap from lane Kiet's `aggregate_k3.py`) into `summary.json` and `TABLE.md`; HTER from `hter_table.py` into `hter.json`; slices from `h3_slices.py` into `slices.json`; noise floor from `replicate_gap.py` into `replicate_gap.json`.

## Gates

- **G1 (mechanism):** met by the unit tests before launch (`patches/test_sim_per_sample.py`).
- **G2 (in-domain non-inferiority): PASS.** Mean test AUC of `fsl_simps` 99.99 (threshold 99.90). Mean test HTER 0.22 % against control 0.94 % (allowed up to 1.94 %).
- **G3 (cross-domain AUC, paired, 3 seeds):** Unidata/Axon +0.061, bootstrap CI [-0.024, +0.138], t CI [-0.118, +0.240]; NUAA +0.013, bootstrap CI [-0.013, +0.052], t CI [-0.075, +0.100]. Both CIs contain 0: **no detectable difference** on either set.

## Reported, not gated (mean of 3 seeds, Unidata/Axon)

| | fsl_official (control) | fsl_simps |
|---|---:|---:|
| AUC live video vs replay | 0.425 | 0.473 |
| AUC live video vs print | 0.144 | 0.194 |
| AUC live image vs mannequin | 0.493 | 0.577 |
| Live video frames scored as spoof at dev threshold | 68.6 % | 66.7 % |
| Live images scored as spoof at dev threshold | 50.4 % | 46.3 % |

Every slice moves in the same direction, but each is a few dozen items and 3 seeds, and all are within the run-to-run noise below. The format shortcut (live video frames scored as spoof) is unchanged.

## Noise floor

The same-kernel control `fsl_official` reproduces E1 and K3 only loosely: same code, same seeds, cross-domain AUC differs by up to 0.093 (Unidata/Axon) and 0.085 (NUAA) between kernels. The control here also had one weaker in-domain seed (2022: AUC 0.9984, HTER 1.87 %), which is why its mean HTER is higher than in E1 (0.21 %). The G2 margin does not depend on that seed.

## Conclusion for the report

Normalising SIM per image is a correctness fix: scores no longer depend on the batch (Q3 measured up to 0.147 before; source `seminar2/lanes/minh/h2q3_audit/audit/h2_q3.json`, key `models.fsl_official.q3_batch`), and in-domain accuracy is unchanged. It is not a generalisation gain. The report may call it a fix for H3, not an improvement of cross-domain performance.
