# Post-hoc calibration on the 12 NUAA checkpoints: result (Minh lane, 2026-12-22)

**In one line: a few enrolment photos stop the system from rejecting real users, but almost every attack type still gets through somewhere, so this is not a usable fix.** Every AUC stays below the 0.80 that the PREREG sets as the minimum for deployment.

Protocol: `seminar2/results/posthoc_20261217/PREREG.md`, unchanged, plus `PREREG_NOTE.md`. Kernels `vkhoinguyen/bm-ph-minh-fsl` and `-erm` (CPU, 6 checkpoints each). 137 Unidata/Axon items, 75 live. Numbers: `out/posthoc_summary.json`, `before_after.json`, `plain_check.json`.

## Check made before reading any adapted number

- ResNet-18: the plain arm reproduces the 2026-11-13 item scores (largest difference 1.2e-7).
- **FSL: it does not.** Largest item difference 0.053 to 0.665, mean 0.004 to 0.041, depending on the checkpoint. The old script scored one image at a time; the new kernel scores in batches, and FSL's SIM divides by the batch maximum, so batch dependence is the likely cause (not tested separately). As `PREREG_NOTE.md` prescribes, the new plain arm is the reference for this study, not the old one.

## Registered endpoints (paired difference from plain, 95 % bootstrap CI)

| Endpoint | ResNet-18 | FSL |
|---|---|---|
| P1: threshold from k live photos, ACER, k = 5 | -12.7 [-18.5, -7.3], improvement | -24.5 [-32.5, -15.7], improvement |
| P1, k = 10 | -14.5 [-20.9, -8.6], improvement | -25.0 [-33.3, -16.3], improvement |
| P2: AdaBN from k live photos, AUC, k = 5 | -4.2 [-8.4, -0.0], worse | -0.7 [-5.5, +4.2], no detectable difference |
| P3: one-class fusion, AUC on 3D mannequins | +26.4 [+16.9, +36.8], improvement | +28.2 [+19.1, +38.1], improvement |

Values in points (x 100).

## Absolute values (%, mean over 6 seeds)

| Model, method | AUC | BPCER | Worst APCER | ACER | BPCER drops and worst APCER does not rise |
|---|---:|---:|---:|---:|---|
| ResNet-18, before | 52.1 | 41.8 | 96.7 | 69.2 | |
| threshold, k = 5 | 52.3 | 12.9 | 99.9 | 56.4 | no |
| threshold, k = 10 | 51.8 | 10.1 | 100.0 | 55.1 | no |
| one-class fusion | 63.6 | 31.1 | 83.2 | 57.2 | yes on means; BPCER CI includes 0 |
| FSL, before | 47.0 | 62.9 | 98.3 | 80.6 | |
| threshold, k = 5 | 47.2 | 11.8 | 100.0 | 55.9 | no |
| threshold, k = 10 | 46.6 | 11.7 | 100.0 | 55.9 | no |
| one-class fusion | 58.1 | 28.9 | 99.2 | 64.0 | no |

## How to read it

- **The P1 "improvement" is not a security gain.** A system that accepts everyone has ACER 50 %. Recalibration moves both models towards that point: BPCER falls by 29 to 52 points while worst APCER reaches about 100 %. The registered verdict stands, but it must not be quoted without the worst APCER.
- **Moving a threshold cannot repair a wrong ranking.** AUC is near 50 % before and after.
- **The one-class direction carries the only ranking signal.** The Mahalanobis score alone (secondary, not a registered endpoint) reaches AUC 72.9 (ResNet-18) and 66.3 (FSL), with worst APCER 71.5 and 93.3. Mannequins were photographed in a different setting from the live faces, so part of this may be the scene and not the face.
- Small set: 9 to 24 items per attack type.
