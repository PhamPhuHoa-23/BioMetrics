# C1 pre-registration: do SynthASpoof-trained models read compression artefacts as "spoof"? (written 2026-12-22, before any C1 run)

## Why

E1 error analysis (`seminar2/notes/error_analysis_e1.md`, section 4, hypothesis 1): training images are uncompressed PNG and replay attacks are 75 % of them, so "screen or compression traces" may be the cheapest shortcut. On Unidata/Axon, FSL flags 70 % of live video frames as spoof against 45 % of live still images. Section 5 of that note names this test as the cheap one that can refute hypothesis 1. It needs no training: inference only, CPU.

## Procedure (`seminar2/lanes/minh/compression_probe.py`)

- Images: SynthASpoof test split (identity-disjoint 70/15/15, split_seed 2022), stratified by species, 200 per species requested (1,000 total; fewer if a species has fewer), sampler seed 2024, faces cropped with the registered MTCNN boxes (scale 1.3), images without a box dropped.
- Conditions applied to the crop at native resolution, before the usual resize and normalisation: clean, JPEG quality 95, 75, 50, 30 (OpenCV), H.264 single frame CRF 23 and 35 (ffmpeg libx264, yuv420p), and a control `down2x` (area downsample by 2, bicubic upsample: loss of detail without block artefacts).
- Models: the six E1 final checkpoints (fsl_official and erm, seeds 2022 to 2024) at their stored dev-EER thresholds. Same subset and order for every condition and model; batch 100.
- Per model and condition: share of live images scored at or above the threshold (`live_flagged`), mean and median live score, AUC, APCER per attack species.

## Validity check (infra, not evidence)

Clean AUC must be at least 0.99 for every checkpoint (E1 test AUC is 0.9998 to 1.0000). If not, the run is an infrastructure failure and nothing is read from it.

## Decision rule, decided now

Let Δ(c) = live_flagged(c) − live_flagged(clean), per checkpoint.

- **H1 supported** if, for both JPEG 30 and H.264 CRF 35: mean Δ over the six checkpoints ≥ +10 percentage points, Δ > 0 in at least 5 of 6 checkpoints, and mean Δ exceeds the mean Δ of `down2x`.
- **H1 refuted** if mean Δ < +2 points for both JPEG 30 and H.264 CRF 35.
- Otherwise **inconclusive**. FSL and ResNet-18 are also reported separately, descriptive only.

## Limits stated in advance

Synthetic test faces, not real cameras; one subset; compression of a still crop is not the full video pipeline (no motion, no inter-frame coding). A positive result shows the models are sensitive to compression traces; it does not prove that compression causes the Unidata/Axon failure.

## Run

One CPU Kaggle kernel `vkhoinguyen/bm-c1-compression` (kernel_main.py in probe mode), checkpoints from a private dataset `vkhoinguyen/bm-e1-ckpt-all` (the six E1 `*_final_s*.pt`). Output pulled to `seminar2/lanes/minh/c1/`; RESULT.md written from `c1_probe.json` only.
