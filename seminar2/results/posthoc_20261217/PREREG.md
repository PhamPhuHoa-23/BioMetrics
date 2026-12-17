# Post-hoc methods on the NUAA checkpoints, cross-data test (registered 2026-12-17, before any run)

No training. Two families of post-hoc methods are applied to the existing NUAA checkpoints and scored on the same
Unidata/Axon cross-data set as `../crossdata_allseeds_20261113/`. This file is committed alone, before any kernel of
this study runs; every later change is listed under "Deviations" in `RESULTS.md`.

## Fixed inputs

- **Checkpoints:** the code-rule ("best") checkpoint of FSL and of ResNet-18 at seeds 2022, 2025, 2026, 2027, 2028,
  2029 (12 checkpoints, private Kaggle dataset `trunkdabest/biometrics-s2-nuaa-allseeds-ckpt`, same files as GitHub
  Release `checkpoints-nuaa-20261113`). Final-step checkpoints are not part of this study.
- **Target set:** the 137 items of the earlier cross-data kernel (75 bona fide; attacks: print_a4 9, print_cutout 9,
  replay_screen 24, mask_3d_mannequin 20), same item list code, MTCNN crop enlarged 1.3x, resize 256, [-1, 1], 8
  evenly spaced frames per video. Item score = mean spoof probability over frames with a face.
- **NUAA side (never target data):** NUAA train bona fide = every image of the official `client_train_face` list.
  NUAA reference set = stratified random subsample of the official NUAA test split, 500 bona fide + 500 attack
  (`numpy.random.default_rng(0)`). NUAA has no dev split; the test split plays that role here (the code-rule
  checkpoint selection already looked at it, so it is not a clean test set in this project anyway).
- **Baseline ("plain"):** the unchanged classifier score, decision `spoof if score >= tau_ref`, where tau_ref is the
  EER threshold on the NUAA reference set (rule of `seminar2/eval/metrics.py`: minimise |APCER - BPCER|, ties by HTER),
  computed per checkpoint.

## Methods

**(a) Enrollment.** Deployment story: at enrollment the system holds k bona fide captures from the new camera.
- Draws: for k in {5, 10} and r in 0..9 (R = 10 draws), `numpy.random.default_rng([20261217, k, r])` picks k of the 75
  bona fide items without replacement. Same draws for every checkpoint and every method (paired).
- **Leave-out:** enrollment items are never scored. The evaluation set of a draw is: all 62 attacks, plus every bona
  fide item whose subject is not among the enrolled subjects (Unidata selfie and video of one person share a subject
  id; Axon files are their own subject).
- **(a1) Threshold recalibration:** with m = floor(0.05 k) (= 0 for k = 5 and 10), tau_enr = the (m+1)-th largest
  enrollment score; decision `spoof if score > tau_enr`, i.e. BPCER on the enrollment items is <= 5%. AUC is unchanged
  by construction; only threshold metrics move.
- **(a2) AdaBN:** every BatchNorm1d/2d layer has its running statistics reset and re-estimated (cumulative average,
  `momentum=None`) from all face crops of the k enrollment items in one forward pass; all other layers stay in eval
  mode, no gradient, affine parameters unchanged. The adapted model scores the evaluation items; its threshold is the
  a1 rule applied to the adapted enrollment scores.
- **(a2-all) Transductive reference:** same, but statistics from all 638 target face crops (bona fide and attacks,
  labels unused, chunks of 64). Upper reference only, not a deployable method; threshold tau_ref of the unadapted
  model.

**(b) One-class score.** Feature = input of the final linear layer (FSL: 512-d after bottleneck BN + ReLU; ResNet-18:
512-d global pool). Gaussian fit (mean + Ledoit-Wolf shrinkage covariance, scikit-learn) on per-image features of all
NUAA train bona fide images. Per item: u = mean over frames of log squared Mahalanobis distance; c = logit of the item
score (clipped to [1e-6, 1 - 1e-6]). Fusion: `fused = (z(c) + z(u)) / 2`, z-scores with mean and SD of c and u on the
NUAA reference set only (never target statistics). Threshold tau_ref_fused = EER threshold of `fused` on the NUAA
reference set. Secondary variants: Mahalanobis alone (u), and literal rank-average `(F_c(c) + F_u(u)) / 2` with F the
empirical CDF on the NUAA reference set.

## Metrics

AUC bona fide vs attacks (pooled and per attack type), APCER per attack type, worst-case APCER, BPCER, ACER =
(worst-case APCER + BPCER) / 2, as in `seminar2/eval/metrics.py`. For (a), every metric of a checkpoint is the mean
over its 10 draws, each draw computed on its own evaluation set; the plain baseline is computed on the same
evaluation set of the same draw.

## Primary endpoints and hypotheses (each tested separately for FSL and for ResNet-18)

| ID | Method | Endpoint (method minus plain, same items) | Hypothesis |
|---|---|---|---|
| P1 | a1, k = 5 and k = 10 | ACER | Enrollment threshold cuts BPCER but raises worst-case APCER; ACER change unknown |
| P2 | a2, k = 5 and k = 10 | pooled AUC | Part of the failure is a camera shift in BN statistics, so AUC rises |
| P3 | b (z fusion) | AUC mannequin vs bona fide | Unseen 3D mannequins lie far from NUAA bona fide features, so AUC rises |

Secondary (reported, no verdict): worst-case APCER, BPCER and per-type AUC deltas for every method; a2-all; a2 vs a1 at
the enrollment threshold; Mahalanobis alone; rank-average fusion; pooled AUC and worst-case APCER for (b).

## Decision rule

Per checkpoint seed, difference = metric(method) - metric(plain) on the same items (and the same draws). Point
estimate = mean over the 6 seeds. 95% CI: percentile bootstrap, 2,000 resamples, `numpy.random.default_rng(0)`; each
resample draws the 6 seeds with replacement and the target items with replacement within each class/attack type,
and uses the same resample for both arms and all draws. Verdict: **improvement** if the CI lies entirely on the
favourable side of 0 (AUC up, error down), **worse** if entirely on the unfavourable side, otherwise **no detectable
difference**. No multiplicity correction (5 primary endpoints x 2 families); stated, not hidden. Null and negative
results are reported as they are. A method that improves but leaves pooled AUC below 0.80 is still described as not
usable for deployment.

## Execution

Inference only, Kaggle CPU kernels (slug prefix `bm-ph-`), checkpoints and data from Kaggle datasets; NUAA images are
fetched inside the kernel and never leave it. Kernels write per-checkpoint JSON (item scores, enrollment draw ids,
NUAA reference statistics), no images. Analysis (`seminar2/posthoc/analyze.py`) runs locally on the pulled JSON. A
kernel that fails for infrastructure reasons is rerun; a seed that still cannot run is reported as missing.
