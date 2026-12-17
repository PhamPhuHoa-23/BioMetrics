# Smoke: pseudo-domain triplet (`--pseudo-domain-triplet`), 200 steps (2026-12-17)

**Purpose:** check that the proposal in `PROPOSAL.md` (then `seminar2/notes/improvement_pseudo_domain.md`) runs end to end on
Kaggle and that its loss term is live. These numbers say nothing about whether the proposal helps
(one seed, 200 steps, capped evaluation sets).

- **Kernel:** `boymagic/bm-fin-pdtri-smoke` (`seminar2/kaggle/synth/pdtri.py smoke`), code bundled from
  commit `67f26af2a382c74752cba496833ce31ac0783101`, UniDefense `6213c4e` + `ablation_switches.py`.
- **GPU** (`nvidia-smi -L` in `progress.log`): 2x Tesla T4, one run per GPU, both started together.
- **Runs:** `fsl_official_pdtri_s2022` (flag on) and `fsl_official_ctrl_s2022` (plain `fsl_official`,
  same seed, split, boxes and smoke settings as the K2 smoke: `--max-dev-samples 400 --max-test-samples 1000
  --val-every 100 --log-every 20 --crossdata-limit 40`, NUAA test lists in full, 9,123 images).
- **Saved here:** logs and `results.json` only (no checkpoints, no `predictions.json.gz`, no plots).

| Check | Evidence |
|---|---|
| rc, wall | both rc 0, 10.0 min each (`status.json`) |
| s/step | 0.9335 (pdtri) vs 0.9349 (ctrl) from `results.json` `sec_per_step` (train time / 200, includes the 18.8 s first step); steps 101 to 200: 0.770 s/step for both (from the running averages at steps 100 and 200 in `train.log`) |
| Every batch holds all pseudo-domains | `pseudo_domain.steps_with_all_domains = 200` of 200, `min_count_any_domain = 5`, every logged step prints `pd_counts=[20, 5, 5, 5, 5]` |
| New term finite and non-zero | `loss_finite_steps = 200`; `tri` = 0.6451 (step 1), 0.4799 (60), 0.3531 (100), 0.1523 (180), 0.1808 (200) |
| FSL's own triplet on the same features (no grad, log only) | `fsl_tri_ref` = 0.2346 (step 1), 0.0049 (60), 0.0000 (100, 160, 180), 0.3446 (200) |
| Control run: FSL triplet | `tri` = 0.2346 (1), 0.0006 (60), 0.0006 (100), 0.0001 (180), 0.0701 (200) |
| Results written | `results.json` + `predictions.json.gz` in the kernel output for both runs; cross-data (40 Unidata/Axon) and NUAA (9,123) scored |
| Inference cost | identical: 12.024 M params, 6.416 GFLOPs at 256x256 for both (`cost` in `results.json`) |

**Observation, not a result** (one seed, 200 steps): test AUC 0.99945 (pdtri) vs 0.99988 (ctrl) on 1,000
test images; Unidata/Axon AUC on 40 samples 0.3025 vs 0.320; NUAA AUC 0.347 vs 0.477. In-domain AUC is
saturated as in the K2 smoke. The lower NUAA AUC of the pdtri run at 200 steps is noted as a warning
for the long runs, not as evidence either way.
