# Pre-registration: end-of-term SynthASpoof campaign (2026-12-17)

Written and committed before any full training run of this campaign was launched.
Only the probe kernel (timing, 20 to 50 step smokes, no full-length training) and the
MTCNN box precomputation had run when this file was committed. Nothing below may be
changed after the first result arrives; any later change goes in a dated "Amendment"
section at the end, with the reason, and the original text stays.

## 1. Protocol (fixed for every run)

- Data: `SynthASpoof.zip` (103,797 PNG, kernel output `chinguyeen/bio-data-synthaspoof-fetch`),
  identity-disjoint split 70/15/15 `train/dev/test`, `split_seed = 2022`, via
  `seminar2/data/synthaspoof.py::split_train_dev_test_by_identity`.
- Face crop: MTCNN (facenet-pytorch, `min_face_size=40`, `min_prob=0.9`), largest face,
  square box enlarged 1.3x; one box file for all runs (`synthaspoof_mtcnn_boxes.json.gz`,
  computed once by kernel `boymagic/bm-fin-boxes`), training runs with
  `--require-boxes --expected-box-keys 103797`. Images without a face are dropped from all
  splits identically and the counts are reported as FTA.
- Training: `seminar2/train_synthaspoof.py` defaults: 4,000 steps, batch 40 (20 live + 20
  spoof balanced over the 4 spoof species), AdamW lr 1e-4, amsgrad, weight decay 5e-5 on
  weights only, `lambda_lf = 1.0`, `lambda_triplet = 0.1`, RandomResizedCrop(0.2-1.0) +
  HorizontalFlip, 256x256, ImageNet ResNet-18 weights (`resnet18-5c106cde.pth`) for every model.
  Dev is evaluated every 500 steps on a stratified dev subsample of at most 4,000 images.
- Code: every kernel bundles the committed files of one git revision (recorded as `rev` in
  each kernel's `status.json`), not the working tree.
- Hardware: Kaggle T4. GPU type is read from `nvidia-smi -L` in each log.

## 2. Runs

| Wave | Model | Seeds | Purpose |
|---|---|---|---|
| E1 | `erm` (ResNet-18) | 2022, 2023, 2024 | fair baseline |
| E1 | `fsl_core` | 2022, 2023, 2024 | self-implemented FSL |
| E1 | `fsl_official` | 2022 | official code, parity check against `fsl_core` (descriptive only) |
| E2 | `fsl_ablation_base` | 2022, 2023, 2024 | FSL with the three components switched off |
| E3 | `fsl_improved` | 2022, 2023, 2024 | lighter, batch-invariant FSL |
| S | `fsl_chroma`, `fsl_ampmix`, `fsl_cdc`, `fsl_ibn_sam`, `fsl_patchspec` | 2022 | screening wave |

Total 18 runs. No run is repeated or replaced because of its result. A run that fails for an
infrastructure reason (no GPU, kernel killed, download failure, crash before `results.json`)
is relaunched with the same model, seed and code revision and the failure is logged.

## 3. Checkpoint and threshold

- Primary checkpoint: **final step** (step 4,000). Secondary: `best_dev` (the dev
  evaluation maximising dev AUC - dev HTER). Both are reported; conclusions use `final`.
- Threshold: the EER point on `dev` for that checkpoint, then fixed and applied unchanged to
  `test` and to every cross-dataset set. Nothing is selected on `test` or cross-data.
  Test-EER numbers in the JSON are for parity tables with the paper only.

## 4. Metrics

In-domain (`test`, primary):
- **Test AUC** (primary), **HTER at the dev-EER threshold** (primary, co-reported).
- Secondary: TAR@FAR 5 % and 1 %, worst-case APCER, BPCER, ISO ACER, BPCER@APCER 5 % / 1 %.

Cross-dataset, zero-shot (no tuning), Unidata/Axon public Kaggle samples exactly as in
`seminar2/kaggle/crossdata_main.py` (live selfie and video, A4 print, cut-out print,
replay, 3D mannequin; videos: 8 evenly spaced frames, score = mean over frames with a face):
- **Pooled AUC** (live vs all attacks) (primary cross-data metric).
- Per-attack AUC (live vs each attack type), worst-case APCER over attack types, BPCER,
  BPCER@APCER 5 %, all at the SynthASpoof dev-EER threshold.
- NUAA (official test lists, pre-cropped Detectedface images): same metrics, if the archive
  downloads in the kernel; if not, NUAA is reported as missing with the reason, never imputed.
- FTA (images without a detected face) is reported per set.

## 5. Decision rules

All model comparisons are paired by seed (same seed, same split, same box file) and by
evaluation sample, using the two-level bootstrap in `seminar2/eval/metrics.py::paired_cluster_bootstrap_ci`
(resample seeds, then samples; 2,000 draws; 95 % percentile CI of the difference).

- Comparison A vs B on a metric: if the 95 % CI of (A - B) excludes 0, report the direction;
  if it contains 0, report **"no detectable difference"**, never "equal" and never "better".
- E1 headline: `fsl_core` vs `erm` on test AUC, test HTER@dev, cross-data pooled AUC.
- E2: `fsl_core` vs `fsl_ablation_base`, same metrics.
- E3 (`fsl_improved` vs `fsl_core`): **non-inferiority margin 1.0 AUC point on test**
  (0.010 AUC). `fsl_improved` is "not worse" on test only if the lower end of the 95 % CI of
  (`fsl_improved` - `fsl_core`) test AUC is above -0.010. Otherwise the claim "accuracy does
  not visibly drop" is not made. Cost (params, GFLOPs, latency) is reported as measured.
- `fsl_official` vs `fsl_core`: one seed, descriptive only (no significance claim).
- With 3 seeds, per-seed numbers are always printed next to any mean.

## 6. Promotion rule for the screening wave S

A variant is promoted to seeds 2023 and 2024 only if, at seed 2022 and the `final` checkpoint:
1. its cross-data (Unidata/Axon) pooled AUC is **at least 0.03 higher** than `fsl_core`
   seed 2022, **and**
2. its test AUC is **not lower than `fsl_core` seed 2022 by more than 1 point** (0.010).

Variants not promoted are reported as single-seed screening results, labelled as such, with
no claim of improvement. A promoted variant is then judged with the E-rules above on 3 seeds;
the screening run itself is not counted as confirmation.

## 7. Outputs

Each run writes `results.json` (all metrics, both checkpoints, history, cost, FTA) and
`predictions.json.gz` (per-image scores for dev, test and cross-data). Checkpoints stay in
the Kaggle kernel output only. Pulled results land in
`seminar2/results/synthaspoof_final_20261217/<kernel-slug>/<model>_s<seed>/`.

## Amendment 2026-12-17 (before any training run)
On hold. Nhóm trưởng phân công lại trong `seminar2/TASKS.md` (commit 367a14d): E1 trên mã gốc (`fsl_official`, `erm`) là việc M2 của Minh, smoke là N2 của Nguyên, `fsl_core` không thuộc kế hoạch thí nghiệm chính, và mọi lượt chạy dài chỉ bắt đầu sau khi Hòa xác nhận. Kế hoạch ở trên (fsl_core, E2/E3, đợt sàng S) chưa chạy lượt nào và không được dùng làm kế hoạch chính. Chỉ có hai kernel đã chạy: `boymagic/bm-fin-probe` (đo tốc độ, 50 bước) và `boymagic/bm-fin-boxes` (tạo hộp MTCNN cho 103.797 ảnh, phục vụ N1). Nếu nhóm dùng lại bất kỳ phần nào, ghi một bản sửa đổi mới có ngày, trước lượt chạy đầu.
