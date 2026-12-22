# C1 result: SynthASpoof-trained models flag compressed live faces as attacks (2026-12-22)

**Verdict under `C1_PREREG.md`: H1 supported.** The validity check passed (clean AUC at least 0.99 for all six checkpoints). Kernel `vkhoinguyen/bm-c1-compression`, CPU, 1,000 test images (200 live, 200 per attack species), 88 min. Numbers: `c1_probe.json`, `verdict.json`; table: `TABLE.md`.

| Rule | JPEG 30 | H.264 CRF 35 |
|---|---:|---:|
| Mean rise in live faces flagged, needs at least +10 points | +100.0 | +99.9 |
| Checkpoints with a rise, needs at least 5 of 6 | 6 | 6 |
| Rise in the `down2x` control, must be smaller | +1.3 | +1.3 |

- On clean images no checkpoint flags a live face. At JPEG quality 95, a mild setting, 67.5 % to 93.0 % of the same faces are flagged (mean 82.0 %). From JPEG 75 down, and at both H.264 settings, 99.5 % to 100 % are flagged.
- Halving the resolution and scaling back flags 0 % to 5 %, so loss of fine detail alone does not explain it.
- FSL and ResNet-18 behave alike here (descriptive only).
- Under compression almost every image is called an attack, so APCER falls to 0 while BPCER rises to about 100 %. Ranking also degrades: with every image at JPEG 30, AUC is 0.57 to 0.88.

## Limits

- This shows sensitivity to compression on synthetic faces. It does not prove that compression causes the Unidata/Axon failure. FSL flags only about 45 % of real live still images there, below the mean of 82 % seen here at JPEG 95, so the effect does not transfer one to one.
- JPEG and H.264 here both subsample colour as well as quantising blocks. The probe cannot say which of the two the models react to.
- One subset, single frames, no inter-frame coding.

## Possible next test (not run, not registered)

Train with random JPEG and H.264 augmentation on both classes and measure cross-domain AUC.
