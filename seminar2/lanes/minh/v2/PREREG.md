# V2 pre-registration: the whole demo chain (PAD gate, then face match) on LFW (written 2026-12-22, before any run)

## Why

V1 measures the face matcher alone. The demo rejects an image at the PAD gate first, so the user sees the combined error. The video also needs one genuine pair, one impostor pair and one wrong decision that the real chain produces.

## Procedure

- Same LFW pairs and code as V1, plus the demo's PAD model and defaults: checkpoint `v1_fsl_best_s2022.bin` (sha256 942e7b1b...), one image at a time (`infer.spoof_prob`), attack if the spoof probability is at least 0.057.
- Enrolment image = first image of the pair, probe = second. Accept = both images pass the PAD gate and cosine is at least 0.70. A missing face counts as a rejection.

## Reported, descriptive (no hypothesis test)

1. BPCER of the PAD gate on LFW images (all LFW images are live faces).
2. Chain-level false rejection on genuine pairs and false acceptance on impostor pairs, with the share of rejections caused by the PAD gate.
3. Example pairs for the video: fixed rule, the first pair in file order for each of: genuine accepted; impostor rejected by the match; genuine rejected by the match; genuine rejected by the PAD gate; impostor accepted (if any).

## Limits stated in advance

One checkpoint trained on NUAA only. LFW has no attacks, so nothing here measures attack detection. LFW is JPEG web photos, not a phone camera.
