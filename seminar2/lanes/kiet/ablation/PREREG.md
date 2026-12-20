# Pre-registration: ablation of the official FSL code on SynthASpoof (task K2, 2026-12-17)

Written and committed before any ablation run (smoke or full) was launched. Nothing below
changes after the first result; later changes go in a dated "Amendment" section at the end
with the reason, and the original text stays. Long runs start only after the team leader confirms.

## 1. What is compared

All runs use the official code (`docs/UniDefense` at commit `6213c4e`, model `FSL`) through
`seminar2/train_synthaspoof.py --model fsl_official`, following Table 4 of Cao & Ma (WACV 2025).

| Config | Run tag (`results.json` "model") | Change from full FSL | How |
|---|---|---|---|
| reference | `fsl_official` | none | Minh's E1 runs (task M2), shared, **not duplicated** here |
| (a) no frequency loss | `fsl_official_nolf` | L_FR weight 0 | `--lambda-lf 0` |
| (b) no triplet loss | `fsl_official_notri` | L_ST weight 0 | `--lambda-triplet 0` |
| (c) DFM off | `fsl_official_nodfm` | Dynamic Frequency Masking never masks (the coin is still drawn, so the NumPy random stream is the same) | `--disable-dfm` (`seminar2/patches/ablation_switches.py`) |
| (d) SIM off | `fsl_official_nosim` | Style-Inhibited Modulation is the identity on F'; decoder and reconstruction loss kept | `--disable-sim` (`seminar2/patches/ablation_switches.py`) |

The switches are checked by `seminar2/patches/test_ablation_switches.py` (defaults identical to
the released code; DFM off never calls `mc_mask` and equals the no-mask branch; SIM off is the
identity and leaves the reconstruction loss unchanged).

Seeds: 2022, 2023, 2024 for each of (a)-(d): 12 runs. The reference uses the same three seeds.

## 2. Fixed protocol (identical to E1)

- `SynthASpoof.zip` (103,797 images), identity-disjoint 70/15/15 split, `split_seed = 2022`.
- One MTCNN box file for every run (kernel `boymagic/bm-fin-boxes`, 1.3x square crop,
  `min_prob 0.9`), `--require-boxes --expected-box-keys 103797`.
- `train_synthaspoof.py` defaults: 4,000 steps, batch 40, AdamW lr 1e-4 (amsgrad, weight decay
  5e-5 on weights only), `lambda_lf 1.0` and `lambda_triplet 0.1` unless the config sets 0,
  ImageNet ResNet-18 initialisation, dev evaluated every 500 steps (at most 4,000 dev images).
- If Minh's E1 reference runs use a different code revision, step count or box file, this
  comparison is not paired and is reported as such (no CI); the ablation runs are then repeated
  with the reference's settings before any claim.

## 3. Checkpoint, threshold, metrics

- Primary checkpoint: final step; `best_dev` reported as secondary.
- Threshold: dev EER point of that checkpoint, applied unchanged to test and cross-data.
- **Primary metric: test AUC**; co-primary: test HTER at the dev-EER threshold.
- Secondary: worst-case APCER, BPCER, BPCER@APCER 5 %, TAR@FAR 1 % on test; cross-data
  (Unidata/Axon) pooled AUC and per-attack AUC; NUAA AUC and HTER if the archive downloads.

## 4. Statistics and decision rule

For each config X in (a)-(d): paired difference X - reference, paired by seed and by evaluation
image, 95 % CI from the two-level bootstrap (seeds, then images; 2,000 draws) in
`seminar2/eval/aggregate_runs.py` (`paired_cluster_bootstrap_ci`), run on the 3 reference
folders plus the 3 folders of X:

    python seminar2/eval/aggregate_runs.py <ref s2022> <ref s2023> <ref s2024> <X s2022> <X s2023> <X s2024> --checkpoint final --split test
    python seminar2/eval/aggregate_runs.py ... --checkpoint final --split crossdata_unidata_axon

- CI of (X - reference) entirely below 0: removing the component **hurts** on that metric.
- CI entirely above 0: removing the component **helps** on that metric.
- CI contains 0: **"no detectable difference"** (not "the component is useless").
- Per-seed numbers are printed next to every mean. Four configs are tested; we report all four
  and make no claim from a single config chosen after the fact.

## 5. Failures

A run that fails for an infrastructure reason (no GPU, killed kernel, download error, crash
before `results.json`) is relaunched with the same config, seed and code revision, and the
failure is logged here. No run is dropped or repeated because of its result.

## 6. Outputs

`seminar2/lanes/kiet/ablation/<kernel slug>/fsl_official_<cfg>_s<seed>/` (was `seminar2/results/ablation_official_20261217/` before the lane move)
(`results.json`, `predictions.json.gz`, `train.log`); smoke logs in `smoke/`. Checkpoints stay
in the Kaggle kernel output.


## Amendment 2026-12-17 (before any long run; follows TASKS.md v2, commit 5f281fa)
- **Reference:** the full-FSL control is now Kiet's own `fsl_official` run (config `full`), seeds 2022-2024, same split, steps, boxes and code revision as the ablations. It is no longer shared with Minh's E1 runs. Paired differences are taken against this control.
- **Configurations:** 6 = full (control), nolf (`--lambda-lf 0`), notri (`--lambda-triplet 0`), nodfm, nosim, and one configuration chosen by Hoa in H3 if needed. If Hoa chooses none, 5 configurations x 3 seeds = 15 runs.
- **Primary endpoint:** in the K2 smoke, in-domain SynthASpoof test AUC was already 1.0 after 200 steps in every configuration, so in-domain AUC cannot separate configurations. Primary endpoint becomes cross-data pooled AUC on Unidata/Axon; co-primary worst-case APCER at the dev-EER threshold; in-domain test AUC/HTER stay as secondary. Decision rule unchanged: 95% paired two-level bootstrap CI (seed + image); a CI containing 0 means no detectable difference.
- **Paths:** patch at `seminar2/lanes/kiet/patches/ablation_switches.py`; outputs under `seminar2/lanes/kiet/ablation/<kernel slug>/`.
- **Launch:** only after Hoa approves the smoke timings (see `seminar2/lanes/kiet/MSG_HOA.md`).

## Amendment 2026-12-18 (before any long run; reasons in `DESIGN_CHECK.md`)
- **Decision rule:** a difference X - control is claimed only when BOTH the two-level paired bootstrap CI (seed + image) and the paired t CI over seeds (df = n_seeds - 1) exclude 0 on the same side. Reason: on NUAA (9,123 images) image noise is negligible, so the bootstrap CI reduces to resampling 3 seeds and excludes 0 whenever all three per-seed differences share a sign; under the null this happened in 29 % of 200 simulated comparisons (t CI: 4 %; both: 4 %). On a Unidata/Axon-sized set the bootstrap alone gave 1 %. Simulation: `ablation/null_sim.py`, `ablation/null_sim_result.txt`.
- **Endpoints:** primary stays Unidata/Axon pooled AUC; NUAA AUC (single format) is reported next to it with the same rule; Unidata/Axon is also reported split into image-only and video-only samples, because live videos scored more spoof-like than live selfies in 24/24 exploratory runs (lanes/nguyen/synthaspoof_reference). Strata are descriptive, no claim from a stratum alone.
- **Pairing:** samples are paired across runs by key (source, attack type, subject id, file name), not by list position; tool `ablation/aggregate_k3.py` (tests `ablation/test_aggregate_k3.py`).
- **Sensitivity stated in advance:** with 3 seeds and a per-seed AUC SD near 0.04, only differences of about 0.14 AUC or more can be detected; a "no detectable difference" result is read with that in mind. Seed count (3 or 5) is Hoa's choice, recorded here before launch.

## Amendment 2026-12-20 (before any long run; launch decision)
- **Launch authorised by Minh 2026-12-20** (decision ledger in STATE.md): no wait for Hòa's confirmation; H3 has chosen no sixth configuration, so 5 configurations x 3 seeds = 15 runs, the control being its own `fsl_official` full-FSL runs.
- **Execution:** one Kaggle kernel `vkhoinguyen/bm-k3-ablation` (Tesla T4 x2, two runs at a time, seed-major order so a cut-off still leaves paired seeds), built by `seminar2/lanes/minh/build_kernel.py` with per-run flags and `--run-tag` (`fsl_official`, `fsl_official_nolf`, `_notri`, `_nodfm`, `_nosim`). Same code revision, boxes dataset, zip (fetch kernel hash `02c3e1a8...`, see lane Minh PREREG amendment), 4,000 steps and flags as E1; switches from `seminar2/lanes/kiet/patches/ablation_switches.py` applied to a fresh clone of 6213c4e inside the kernel (patch test: 5 passed, 1 skipped).
- Analysis tool and sensitivity statement above are unchanged: with 3 seeds only differences near 0.14 AUC are detectable.
