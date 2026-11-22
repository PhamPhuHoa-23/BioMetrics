# Pilot: band-consensus score on a model trained on SiW-Mv2 (2026-11-18)

Question: does s = z0 - max_i c_i = min_i z_i (report section 5.2) rank live above spoof better than z0?
z = live margin logit(real) - logit(attack); z_i = same after removing DFM disc i (i = 1..8) from the encoder features.

## Setup (small, single seed: a pilot, not a reproduction of any paper table)
- Data: SiW-Mv2 from the UniAttack release (cropped faces, lmdb). Subsample: 1,500 live + 1,500 spoof frames of the official
  train split for training; 800 live + 800 spoof frames of the official test split for testing (`seminar2/data/prepare_siw_subset.py`).
- Model: official FSL, 3,000 steps, seed 2022, RTX 4060 laptop GPU, about 11 minutes. Checkpoints are not in git.
  "final" = step 3000 (no test-set selection); "best" = step chosen by the engine's rule on the test split (optimistic).
- Unseen domain: 140 first frames of MSU-MFSD (35 live, 105 attack) from a third-party re-upload (unlicensed; kept out of git), Haar face crop.
- Windows port of the engine: no wandb, single process without DDP/gloo, num_workers 0, shared lmdb handles.

## AUC (real = positive)
| Test set | ckpt | z0 | s = min_i z_i (8 masks) | s (first 3 masks) | mean_i z_i |
|---|---|---|---|---|---|
| SiW-Mv2 test subset (same dataset) | final | 0.9712 | 0.9567 | 0.9622 | 0.9719 |
| SiW-Mv2 test subset | best | 0.9821 | 0.9386 | 0.9691 | 0.9817 |
| MSU first frames (unseen, n=140) | final | 0.9069 | 0.8378 | 0.8781 | 0.9129 |
| MSU first frames | best | 0.8348 | 0.6762 | 0.7725 | 0.8256 |

Penalty sweep z0 - k*max_i c_i, final ckpt: SiW k = 0.1 / 0.25 / 0.5 / 1.0 -> 0.9715 / 0.9717 / 0.9717 / 0.9567;
MSU -> 0.9067 / 0.9067 / 0.9031 / 0.8378. No k helps beyond noise.

## Reading
- The consensus score s does NOT improve AUC here; with 8 masks it lowers it, on the same dataset and on an unseen one.
- Live images have a LARGER max_i c_i than spoof images (mean 9.0 vs 2.9 on SiW test, final ckpt), the opposite of the
  assumption that spoofs lean on a single band. Taking the minimum therefore lowers live scores more than spoof scores.
- Averaging over masks is neutral (+0.0007 on SiW, +0.006 on MSU, within noise at n=140).
- Caveats: one seed, 3,000 training frames, 1,600 test frames, MSU set has only 35 live images; no OCIM data.
- Inference cost (random weights, batch 32, GPU): 0.90 ms/image with no mask, 1.34 ms with 3 masks, 2.06 ms with 8 masks.
