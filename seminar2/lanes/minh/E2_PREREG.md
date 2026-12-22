# E2 pre-registration: FSL "Base" (paper Table 4) on the official code (written 2026-12-22, before any E2 run)

## Why

The paper's Table 4 starts from a Base model (no frequency reconstruction loss, no DFM, no SIM; triplet loss kept) and reports that adding the three parts lowers average HTER from 14.95 to 7.40. K3 removed one part at a time and found no detectable difference anywhere (`seminar2/lanes/minh/k3/RESULT.md`). E2 removes all three at once, which is the paper's own comparison and the largest possible effect of the parts. It also fills the "FSL tắt ba thành phần" row of the final report.

## The configuration

`fsl_base` = `fsl_official` with `--lambda-lf 0 --disable-dfm --disable-sim --run-tag fsl_base` (K3 switches from `seminar2/lanes/kiet/patches/ablation_switches.py`, read only). Triplet weight unchanged (0.1). Stacking test: `seminar2/lanes/minh/patches/test_base_stack.py` (2 passed on 2026-12-22: train step runs, DFM masking never called, finite gradients; eval output equals SIM-off model).

## Runs

One kernel `vkhoinguyen/bm-e2-base`, 2 x T4, two runs at a time, seed-major. Arms: `fsl_base` and a same-kernel control `fsl_official`, seeds 2022, 2023, 2024 = 6 runs. Everything else as E1, K3 and H3: 4,000 steps, identity-disjoint 70/15/15 split (split_seed 2022), ImageNet ResNet-18 weights, MTCNN boxes (103,797 keys), SynthASpoof zip from `vkhoinguyen/bm-synthaspoof-fetch`, dev-EER thresholds, final checkpoint primary.

## Gates, decided now

- **G1 (in-domain):** reported, not gated: the test split is saturated in every earlier run (AUC 0.9999 to 1.0000).
- **G2 (the question, cross-domain AUC):** paired difference `fsl_official - fsl_base` on Unidata/Axon and on NUAA, 3 seeds, aggregated by `seminar2/lanes/kiet/ablation/aggregate_k3.py --control fsl_base` (two-level bootstrap + t CI over seeds). "The three parts help" only if both CIs lie above 0 on that set; "harm" if both below; otherwise "no detectable difference".
- **Noise floor stated in advance:** the same code and seed in three kernels moved `fsl_official` cross-domain AUC by up to 0.093 (Unidata/Axon) and 0.085 (NUAA) (`seminar2/lanes/minh/h3/replicate_gap.json`). A same-kernel paired difference smaller than that is not read as an effect even if a CI happens to exclude 0; this is written in RESULT.md either way.
- **Expected outcome (written to be falsified):** no detectable difference, as in K3.
- **Descriptive only:** `fsl_base` versus E1 ResNet-18 (different kernel, different network), no claim.

No other variant is run under this registration. Numbers reach the report only after the aggregator writes them to JSON in `seminar2/lanes/minh/e2/`.

## Commands

    STAGE="$TMPDIR/minh-stage-e2"
    python3 seminar2/lanes/minh/build_kernel.py --slug bm-e2-base --owner vkhoinguyen --synth-src vkhoinguyen/bm-synthaspoof-fetch \
      --run "fsl_official:2022:fsl_base:--lambda-lf 0 --disable-dfm --disable-sim --run-tag fsl_base" --run fsl_official:2022 \
      --run "fsl_official:2023:fsl_base:--lambda-lf 0 --disable-dfm --disable-sim --run-tag fsl_base" --run fsl_official:2023 \
      --run "fsl_official:2024:fsl_base:--lambda-lf 0 --disable-dfm --disable-sim --run-tag fsl_base" --run fsl_official:2024 \
      --stage-root "$STAGE"
    python3 ~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py run vkhoinguyen -- kernels push -p "$STAGE/bm-e2-base"
