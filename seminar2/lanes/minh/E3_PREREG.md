# E3 pre-registration: lightweight FSL on the official code (written 2026-12-22, before any E3 run)

## Why this experiment

The report asks whether FSL can be made lighter without losing what it does. The self-implemented model showed that replacing the decision block `ResBlock2` (4.7M parameters) by a global spectral filter block (0.57M) did not hurt (SiW-Mv2, 3 seeds, mean AUC 92.95 against 91.88, paired difference +1.06 with standard error 1.11; `final/report/ch4-code.tex`, table `tab:remove`). That run used our own code, a different data set and a different protocol, so it does not transfer. E3 asks the same question on the official code (UniDefense commit 6213c4e) and on our SynthASpoof protocol, with the same training recipe as E1 and H3.

E3 is a package of three changes on `fsl_official`. It is a cost experiment first: the expected and acceptable outcome is "same accuracy, far fewer parameters and less inference compute". It is not expected to fix cross-domain generalisation (H3 showed that the batch dependence is not the cause, `seminar2/lanes/minh/h3/RESULT.md`).

## The three changes

1. **SIM normalised per sample**: `--sim-per-sample`, `seminar2/lanes/minh/patches/sim_per_sample.py`, as in H3. Included so that the lite model has no batch dependence at inference.
2. **Decoders 2 and 3 skipped at inference**: in the official forward only `dec_block1` feeds SIM; `dec_block2` and `dec_block3` feed only the training losses (`im_gray_ds`, `loss_dict`, both under `if self.training`). So the released forward does need an edit to save the compute, but it is a cost change only: logits are bit-identical (tested), training is untouched. It is part of `spectral_block.py` and is switched on by `--spectral-block`. No separate flag is run.
3. **Spectral decision block**: `--spectral-block`, `seminar2/lanes/minh/patches/spectral_block.py`. `ResBlock2` is replaced by `GlobalSpectralBlock(512, 8)`: a learned complex filter per channel and frequency on `rfft2` of the 8x8 feature map, two 1x1 convolutions with batch norm, identity shortcut (the block called V5 in `seminar2/models/fsl_core.py`, ported text for text). Default off: the forward pass is the released code.

## Mechanism check (gate G1, already met)

`seminar2/lanes/minh/patches/test_spectral_block.py`, 10 passed on 2026-12-22 (Mac CPU, random weights, no data): switch off gives the same parameters and the same eval and train outputs as the released code, alone and stacked on the H3 and K3 patches; switch on gives output shape (batch, 2) and block input and output (batch, 512, 8, 8); decoders 2 and 3 are not called in eval and are called in training, with identical logits; stacked with `--sim-per-sample` each image scores the same alone and in a batch (gap < 1e-5); stacked with the K3 switches it runs; one backward step reaches every block parameter and moves the filter. Measured parameters: `ResBlock2` 4,721,664, `GlobalSpectralBlock` 567,296, whole FSL 12,023,970 released and 7,869,602 lite (all decoders still stored in the checkpoint; the 185,184 parameters of decoders 2 and 3 are unused at inference). The existing tests still pass (`test_sim_per_sample.py` 6, `test_aggregate_k3.py` 6, `test_ablation_switches.py` 5 with 1 skipped for a missing image library on the Mac).

## Runs

One kernel `vkhoinguyen/bm-e3-lite`, 2 x T4, two runs at a time, seed-major order. Arms: `fsl_lite` (`fsl_official` + `--sim-per-sample --spectral-block --run-tag fsl_lite`) and a same-kernel control `fsl_official`, seeds 2022, 2023, 2024 = 6 runs. Everything else as E1 and H3: 4,000 steps, identity-disjoint 70/15/15 split (split_seed 2022), ImageNet ResNet-18 weights, MTCNN boxes (103,797 keys), SynthASpoof zip from `vkhoinguyen/bm-synthaspoof-fetch`, dev-EER thresholds, final checkpoint as the primary checkpoint, optimiser and weight decay unchanged (the filter tensor is decayed like every weight with more than one dimension).

## Noise floor, stated before the data

The same code and the same seed in two different kernels moves the control AUC. Measured over E1, K3 and H3 (`seminar2/lanes/minh/h3/replicate_gap.json`, `fsl_official`): largest same-seed gap 0.0016 in-domain test, 0.0929 on Unidata/Axon and 0.0854 on NUAA (means 0.0005, 0.0456, 0.0375). Control cross-domain AUC itself is 0.34 to 0.47 on Unidata/Axon and 0.14 to 0.27 on NUAA, below chance. With three seeds the paired t interval is wide (H3 half-widths about 0.2), so G3 can only call an effect larger than roughly 0.2 "improves". A cross-domain gain below 0.093 is reported as inside the cross-kernel noise floor even when a CI happens to exclude 0. This is a wording rule, not a change of gate.

## Gates, decided now

- **G1, mechanism:** met, see above.
- **G2, in-domain non-inferiority:** mean test AUC of `fsl_lite` >= 99.90 (0.9990) and mean test HTER (dev-EER threshold) <= control mean + 1.0 percentage point. If G2 fails, E3 is reported as harmful in-domain and nothing else is claimed; the cost reduction is then not a free saving.
- **G3, cross-domain (the question):** paired difference `fsl_lite - fsl_official` in AUC on Unidata/Axon and on NUAA, 3 seeds, `seminar2/lanes/kiet/ablation/aggregate_k3.py` unchanged (two-level paired bootstrap over seed and image, 2000 draws, plus the paired t interval over seeds). "Improves" only if both CIs lie above 0 on that set; "harms" if both lie below 0; otherwise "no detectable difference". Cross-domain HTER is not a gate. Because `--run-tag fsl_lite` writes the arm into `results.json`, the aggregator is called directly with `--control fsl_official`; its verdict words say "removing hurts / helps", read them as "lite harms / improves".
- **Reported, not gated:** parameters, GFLOPs and latency of one 256x256 image from `results.json` `cost` (measured in eval mode, so the decoder skip counts; the decision block saves 4.15M parameters); seconds per step; per-slice AUC on Unidata/Axon (live video against replay, live video against print) with `h3_slices.py`; share of live video frames scored as spoof.

## What E3 cannot say

E3 stacks three changes, so a cross-domain difference cannot be assigned to the spectral block alone. The SIM part is already known from H3 (no detectable difference); the decoder skip changes no score. A difference would still be read as "the lite package", not as "the spectral filter generalises". The earlier V5 result came from a different code base and is not re-used as evidence here. The H3 arm is not re-run in this kernel, and comparing across kernels is limited by the noise floor above.

No other variant is run under this registration. Numbers from this kernel reach the report only after the aggregation scripts write them to a JSON file in the repo.

## Build and push (not run)

Build from the main checkout, where the gitignored NUAA id file `seminar2/data/.nuaa_drive_id` exists (a fresh worktree has none and would build without NUAA). Use a commit that contains the patch, the plumbing and this file:

```
python3 seminar2/lanes/minh/build_kernel.py --slug bm-e3-lite --owner vkhoinguyen --stage-root "$TMPDIR/e3-stage" \
  --synth-src vkhoinguyen/bm-synthaspoof-fetch --steps 4000 \
  --run fsl_official:2022:fsl_lite:"--sim-per-sample --spectral-block --run-tag fsl_lite" --run fsl_official:2022 \
  --run fsl_official:2023:fsl_lite:"--sim-per-sample --spectral-block --run-tag fsl_lite" --run fsl_official:2023 \
  --run fsl_official:2024:fsl_lite:"--sim-per-sample --spectral-block --run-tag fsl_lite" --run fsl_official:2024
python3 ~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py run vkhoinguyen -- kernels push -p "$TMPDIR/e3-stage/bm-e3-lite"
```

Check before pushing: the kernel header printed by the builder shows `NUAA_ID` not `None`; `vkhoinguyen/bm-minh-boxes` exists (as for H3); the first lines of `status.json` after the run show `e3_patch` patched four times and `nvidia-smi` lists two T4. Pull with `kaggle_pool.py output vkhoinguyen/bm-e3-lite seminar2/lanes/minh/e3`, then aggregate:

```
python3 seminar2/lanes/kiet/ablation/aggregate_k3.py seminar2/lanes/minh/e3/*_s20* --control fsl_official --checkpoint final \
  --json-out seminar2/lanes/minh/e3/summary.json --md-out seminar2/lanes/minh/e3/TABLE.md
python3 seminar2/lanes/minh/hter_table.py seminar2/lanes/minh/e3/*_s20* --json-out seminar2/lanes/minh/e3/hter.json
```
