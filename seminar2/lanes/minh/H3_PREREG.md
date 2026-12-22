# H3 pre-registration: SIM normalised per sample (written 2026-12-20, before any H3 run)

## Why this change

Q3 measured that FSL's score of one image moves by up to 0.147 when the rest of its batch changes, while ResNet-18 moves by 1e-8 (`seminar2/lanes/quy/sim_batch/RESULT.md`). The code cause is one line, `style_resi / style_resi.max()` at `docs/UniDefense/model/fsl.py:256`, which takes the maximum over the whole batch. The survey of single-change candidates ranked this first (`seminar2/notes/survey_h3_candidates.md`).

## The one change

`seminar2/lanes/minh/patches/sim_per_sample.py` divides by the maximum of each sample over channels (`.max(dim=-1, keepdim=True).values`). Default off; the training script turns it on with `--sim-per-sample`. Tests (`seminar2/lanes/minh/patches/test_sim_per_sample.py`, 6 passed on 2026-12-20): with the switch off the forward pass equals the released code (alone and stacked on the K3 ablation patch); with it on each image scores the same alone and in a batch (gap < 1e-5); the released code fails that check (gap 2.2e-4 on random weights past warm-up).

## Runs

One kernel `vkhoinguyen/bm-h3-simps`, 2 × T4, two runs at a time, seed-major order. Arms: `fsl_simps` (fsl_official + `--sim-per-sample`) and a same-kernel control `fsl_official`, seeds 2022, 2023, 2024 = 6 runs. Everything else as E1: 4,000 steps, identity-disjoint 70/15/15 split (split_seed 2022), ImageNet ResNet-18 weights, MTCNN boxes (103,797 keys), SynthASpoof zip from `vkhoinguyen/bm-synthaspoof-fetch`, dev-EER thresholds, final checkpoint as the primary checkpoint. The control re-run also gives a run-to-run noise floor against E1 (same seeds, same code with the switch off).

## Gates, decided now

- **G1, mechanism (already met by construction):** unit test above. Not re-measured on GPU checkpoints unless time allows.
- **G2, in-domain non-inferiority:** mean test AUC of `fsl_simps` ≥ 99.90 and mean test HTER ≤ control mean + 1.0 percentage point. If G2 fails, H3 is reported as harmful in-domain and nothing else is claimed.
- **G3, cross-domain (the question):** paired difference `fsl_simps − fsl_official` in AUC on Unidata/Axon and on NUAA, 3 seeds, bootstrap CI as in M4 (`aggregate_m4.py`). "Improves" only if the CI lies above 0 on that set; "harms" if below; otherwise "no detectable difference". Cross-domain HTER is not a gate (the failure is in ranking, `seminar2/notes/error_analysis_e1.md`).
- **Reported, not gated:** per-slice AUC on Unidata/Axon (live video vs replay, live video vs print), share of live video frames scored as spoof.

No other variant is run under this registration. Numbers from this kernel reach the report only after the aggregation script writes them to a JSON file in the repo.

## Note 2026-12-22 (after the runs; changes no gate)

The Q3 file cited above was removed from lane Quý on 2026-12-22 (commit b7412a8, Quý will redo Q3 himself). The same numbers come from Minh's kernel output, re-pulled to `seminar2/lanes/minh/h2q3_audit/audit/h2_q3.json` (`models.fsl_official.q3_batch.max_abs_diff` = 0.1473).
