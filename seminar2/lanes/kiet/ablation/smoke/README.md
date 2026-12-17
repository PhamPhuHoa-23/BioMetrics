# K2 smoke: 200 steps per ablation config (2026-12-17)

**Purpose:** check that each config of the official-code ablation runs end to end on Kaggle
before the long runs. These numbers say nothing about the ablation itself (200 steps and capped
evaluation sets).

- **Kernel:** `boymagic/bm-fin-k2-smoke` (`seminar2/kaggle/synth/ablation.py smoke`). It ran on
  2x Tesla T4 (from `nvidia-smi -L` in `progress.log`), one config per GPU, two configs at a
  time. Code is bundled from commit `199844567c130e2d4710f29eb2f628d2b311d665`.
- **Patch:** `seminar2/patches/ablation_switches.py` (moved to `seminar2/lanes/kiet/patches/` on 17/12) applied all 4 edits to UniDefense `6213c4e`
  (`status.json` → `ablation_patch`).
- **Boxes:** `boymagic/bm-fin-boxes`, 103,797 keys, 50 images without a face (0.048 %). The run
  used `--require-boxes --expected-box-keys 103797`. Faces missing per split: train 34, dev 7, test 9.
- **Smoke settings:** `--steps 200 --max-dev-samples 400 --max-test-samples 1000 --val-every 100
  --crossdata-limit 40`, NUAA test lists in full (9,123 images).

| Config (run tag) | Flags seen in `results.json` | rc | s/step | Wall |
|---|---|---|---|---|
| `fsl_official_nolf` | `lambda_lf 0.0` | 0 | 1.046 | 10.5 min |
| `fsl_official_notri` | `lambda_triplet 0.0` | 0 | 1.045 | 10.5 min |
| `fsl_official_nodfm` | `disable_dfm true` | 0 | 0.364 | 7.5 min |
| `fsl_official_nosim` | `disable_sim true` | 0 | 0.364 | 8.0 min |

- **Loss check:** the logged loss terms match the flags. In `nolf`, total = ce + 0.1 x triplet
  (the frequency loss is logged but has weight 0). In `notri`, total = ce + frequency loss.
- **Speed:** the first pair is slower because it read the zip cold, as the probe also showed.
- **Data check:** every run trained on 72,620 images, scored 40 Unidata/Axon samples and 9,123
  NUAA images, and wrote `results.json` and `predictions.json.gz`.
- **Observation, not a result:** test AUC is already 1.0 on the 1,000-image test subsample after
  200 steps for all four configs. In-domain SynthASpoof test AUC may saturate in the long runs
  too, so cross-data metrics may carry most of the signal. Do not read this as an ablation result.
