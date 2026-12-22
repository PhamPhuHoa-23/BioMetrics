# V1, V1b, V2 results: the demo's face verifier and the full chain on LFW (2026-12-22)

**In one line: at the demo's cosine threshold of 0.70 no impostor gets in, but about one genuine attempt in four is rejected. The borrowed threshold is too strict.**

Kernels `vkhoinguyen/bm-v1-verifier`, `bm-v1b-central`, `bm-v2-chain` (CPU). LFW View 2: 3,000 genuine and 3,000 impostor pairs, 7,701 images, no failure to acquire. Numbers: `v1/summary.json`, `v1b/summary.json`, `v2/summary.json`.

| | V1, demo code as is (registered) | V1b, central face (diagnostic, not registered) |
|---|---:|---:|
| FMR at 0.70 | 0.00 % [0.00, 0.12] | 0.00 % [0.00, 0.12] |
| FNMR at 0.70 | **24.83 %** [23.30, 26.42] | 20.97 % [19.52, 22.47] |
| EER | 4.57 % | 0.63 % |
| AUC | 97.98 % | 99.94 % |
| TAR at FAR 1 % (10-fold) | 94.87 % | 99.53 % |
| TAR at FAR 0.1 % (10-fold) | 91.07 % | 98.13 % |
| Threshold for FAR 0.1 % | 0.553 | 0.495 |

- Registered rule 4 fires (FNMR above 5 %, FMR below 0.1 %): the threshold is too strict; the cross-validated suggestion is 0.55. The demo default was not changed.
- **Why V1 is far below the accuracy listed for these weights:** the demo keeps the largest face, and some LFW photos hold a larger bystander. Taking the face nearest the centre changed 195 of 7,701 images. Of the 138 genuine pairs below 0.3, 130 contained such an image, and only 8 pairs stay below 0.3 afterwards. Pairs whose face did not change kept exactly the same score.
- For a phone selfie with one face the V1b column is the closer estimate; for a crowded photo V1 is.

## V2: PAD gate, then match

| Outcome | Genuine pairs (3,000) | Impostor pairs (3,000) |
|---|---:|---:|
| Accepted | 2,178 (72.6 %) | 0 |
| Rejected by the PAD gate | 119 (4.0 %) | 208 (6.9 %) |
| Rejected by the match | 703 (23.4 %) | 2,792 (93.1 %) |

The PAD gate flags 200 of 7,701 live images (BPCER 2.6 %) at its demo threshold 0.057.

## Limits

LFW is web photos of public figures; VGGFace2 may share identities with it; images repeat across pairs, so intervals are approximate. LFW has no attacks, so nothing here measures attack detection. One PAD checkpoint.
