# Cross-spoof pilot on SiW-Mv2 (2026-11-18)

Leave-one-attack-type-out on SiW-Mv2 (UniAttack release): train FSL on live + 13 spoof types, test on live + the held-out type.
One seed (2022), 2,000 steps (about 6-9 min per run on an RTX 4060 laptop GPU), 12 runs. Pilot, not a reproduction of any paper table.

Data (`seminar2/data/prepare_siw_types.py`): train 1,500 live + 3,040 spoof frames (13 types, at most 250 frames per type);
test 800 live frames + 250 frames of the held-out type. Code variants: `seminar2/local/make_variants.py`; runner:
`seminar2/local/run_siw_types.py`; frame-level scoring: `seminar2/local/eval_frames.py`. Windows port of the engine (no wandb,
single process, no DDP, num_workers 0). Checkpoints are not in git.

## Variants
- V0 original FSL.
- V1 DFM also masks the rim: rings l1 = 9..16 (two per mask) added to the 8 released masks (the released code never masks 113 of the 256 positions).
- V2 SIM as a real spectral filter: one gate per (channel, frequency) = 1 - |E_enc - E_dec| / max, applied to the complex spectrum
  (the released code scales the real and imaginary stacks with two different per-channel weights, which equals m*F + d*F rotated by 180 degrees).
- V3 DFM off (ablation).

## AUC of the live score z = logit(real) - logit(attack), real = positive, FINAL checkpoint, frame level (primary)
| Variant | Replay | Paper | Mannequin | mean |
|---|---|---|---|---|
| V0 original FSL | 0.8553 | 0.9233 | 0.9591 | **0.9126** |
| V1 DFM also masks rim (l1 9..16) | 0.8177 | 0.9046 | 0.9697 | **0.8973** |
| V2 SIM as a real spectral filter | 0.8634 | 0.9480 | 0.9450 | **0.9188** |
| V3 DFM off | 0.8518 | 0.9347 | 0.9767 | **0.9210** |

## Same, scored by the engine (average per video folder, only a few dozen test units per fold), final step
| Variant | Replay | Paper | Mannequin | mean |
|---|---|---|---|---|
| V0 original FSL | 0.8776 | 0.9256 | 0.9833 | **0.9288** |
| V1 DFM also masks rim (l1 9..16) | 0.8704 | 0.9149 | 0.9808 | **0.9220** |
| V2 SIM as a real spectral filter | 0.8717 | 0.9493 | 0.9630 | **0.9280** |
| V3 DFM off | 0.8669 | 0.9410 | 0.9873 | **0.9317** |

## Frame level, BEST checkpoint by the engine's rule (it looks at the test split: optimistic)
| Variant | Replay | Paper | Mannequin | mean |
|---|---|---|---|---|
| V0 original FSL | 0.8553 | 0.9567 | 0.9744 | **0.9288** |
| V1 DFM also masks rim (l1 9..16) | 0.8177 | 0.9441 | 0.9594 | **0.9071** |
| V2 SIM as a real spectral filter | 0.8634 | 0.9601 | 0.9741 | **0.9325** |
| V3 DFM off | 0.8465 | 0.9583 | 0.9723 | **0.9257** |

## Reading
- No variant is clearly better. Differences between variants (about 0.01-0.03) are of the same size as the step-to-step swings
  of a single run (the engine's AUC moves by up to 0.09 between evaluations of the same run, e.g. Replay V0: 0.79 to 0.88).
- V2 (+0.006 on average) is ahead on Replay and Paper and behind on Mannequin; V1 is behind on two folds;
  V3 (DFM off) is not worse than V0 here (+0.008 on average), so this pilot does not reproduce the ablation gain reported for DFM.
- Caveats: one seed, 3,040 spoof training frames, 2,000 steps, 250 held-out frames per fold, SiW-Mv2 only (no OCIM / HQ-WMCA images).
  Needed before any claim: at least 3 seeds per variant and fold.

# Update 2026-11-19: three seeds, spectral decision block (V5-V7), amplitude mixing (V4)

Seeds 2022-2024 for V0, V3, V4, V5, V6, V7 (V1 and V2 stay single-seed). 54 more runs, same data and protocol as above.
Only the final checkpoint ("latest") is scored: the engine's "best" checkpoint is selected on the test set, so `best_model.bin`
files were deleted to free disk (ckpts are not in git anyway). Frame-level AUC, real = positive; mean +- sd over 3 seeds.

Extra variants (`make_variants.py`):
- V4: DFM replaced by amplitude mixing on the encoder-feature spectrum (phase and label kept, lambda ~ U(0,1) per sample).
- V5: `ResBlock2` (two 3x3 convs, 4.7M params) replaced by a Fourier-operator block: `y = irfft2(W * rfft2(x))`, W complex per
  (channel, frequency) on the 8x8 map, then two 1x1 convs + residual (0.57M params). W starts at identity + 0.02 noise.
- V6: as V5 but W frozen at the identity (control).
- V7: as V5 but W stored as delta, `W = 1 + 20 * delta` (effective step x20 so that the filter can move).

| Variant | Replay | Paper | Mannequin | Mean |
|---|---|---|---|---|
| V0 original | 0.885 +- 0.021 | 0.942 +- 0.014 | 0.929 +- 0.026 | 0.9188 |
| V3 DFM off | 0.889 +- 0.028 | 0.922 +- 0.012 | 0.957 +- 0.015 | 0.9229 |
| V4 amplitude mixing | 0.890 +- 0.033 | 0.932 +- 0.019 | 0.959 +- 0.013 | 0.9271 |
| V5 Fourier block | 0.897 +- 0.022 | 0.944 +- 0.006 | 0.948 +- 0.001 | 0.9295 |
| V6 Fourier block, W frozen | 0.884 +- 0.030 | 0.946 +- 0.011 | 0.916 +- 0.004 | 0.9154 |
| V7 Fourier block, W learns fast | 0.871 +- 0.058 | 0.944 +- 0.007 | 0.934 +- 0.012 | 0.9164 |

Paired differences (same seed and fold, 9 pairs): V3-V0 +0.004 (sd 0.028, 5 wins); V4-V0 +0.008 (sd 0.040, 5 wins);
V5-V0 +0.011 (sd 0.031, 5 wins); V6-V0 -0.003 (sd 0.022, 4 wins); V7-V0 -0.002 (sd 0.033, 5 wins); V7-V6 +0.001 (sd 0.025, 4 wins).

## Reading
- Nothing separates from V0 beyond seed noise (sd of paired differences 0.02-0.04, effects 0.00-0.01).
- V5's learned W barely leaves its initialisation: mean |W - 1| = 0.0256 vs init-noise level 0.0226. With the x20 step (V7) the
  radial profile of mean |W| over l1 rings 0..8 is 1.039, 0.931, 0.965, 0.991, 0.996, 0.995, 0.996, 0.998, 0.998
  (`v7_filter_profile.json`): small changes at the lowest rings only. V6 (W frozen) and V7 score the same, so the Fourier
  filter is not what V5's small edge (if any) comes from.
- What can be said: a 0.57M-parameter block matches the original 4.7M-parameter block here; the spectral part is not shown to help.
- Caveats: 3 seeds, 3,040 spoof training frames, 2,000 steps, 250 held-out spoof frames per fold; not a paper-table reproduction.
- Engineering notes: the torchvision compiled ops were blocked by a Windows Application Control policy at evaluation time;
  `eval_frames.py` falls back to inert placeholders for torchvision (inference of FSL needs only `rgb_to_grayscale`, whose output
  does not enter the class score).

Note on naming: the report (section 5.2) calls the learned filter G; in the code and in the JSON files it is `filt` / W.
The consensus score (min over band-removed scores) was dropped from the report text for space; its numbers are in `seminar2/results/siw_consensus_pilot_20261118/RESULTS.md`.

Correction (2026-11-19, later): the table above uses population sd (ddof=0). The report's Table 5.1 uses the sample sd (ddof=1, n=3) and exact
rounding: V0 91.9, V3 92.3, V4 92.7, V5 92.9 (92.946), V6 91.5. V5 - V0 = +1.07 (paired sd 3.3, 5 of 9 pairs), V6 - V5 = -1.41.


# Update 2026-11-20: two more tuning variants of the Fourier block (V8, V9), 3 seeds x 3 folds

- V8: GFNet-style filter, random complex init (effective W ~ N(0,1) = 20 x 0.05 randn), effective step x20.
- V9: FNO-style truncation: only low modes kept (|ky| <= 2, kx <= 2), W = 1 + 20 * delta inside the kept modes.
- Same data, protocol, 2000 steps, final ("latest") checkpoint, frame-level AUC with real = positive, SAMPLE sd (ddof=1) over 3 seeds.
- pilot_frame_auc.json was recomputed for all 78 runs; the 60 earlier entries are bit-identical to the previous file.

| variant | Replay | Paper | Mannequin | mean |
|---|---|---|---|---|
| V0 original FSL | 88.5 +- 2.5 | 94.2 +- 1.8 | 92.9 +- 3.2 | 91.88 |
| V5 Fourier block | 89.7 +- 2.6 | 94.4 +- 0.8 | 94.8 +- 0.1 | 92.95 |
| V8 random init (GFNet-style) | 89.9 +- 2.8 | 93.2 +- 1.5 | 94.4 +- 1.4 | 92.49 |
| V9 low modes only (FNO-style) | 88.0 +- 2.8 | 92.8 +- 2.8 | 95.8 +- 1.7 | 92.22 |

Paired differences against V0 (9 pairs, same fold and seed): V5 +1.06 (sd 3.34, se 1.11, 5 wins); V8 +0.61 (sd 3.63, se 1.21, 4 wins); V9 +0.34 (sd 3.99, se 1.33, 4 wins).
Conclusion: none of the tuning variants separates from seed noise, and none beats V5. Report section 5.2 states this.
Note: V8/V9 runs are a second round after seeing V5-V7, chosen as the planned next steps, not as a search for the best score.
