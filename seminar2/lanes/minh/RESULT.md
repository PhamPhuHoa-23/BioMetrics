# M4 summary (2026-12-20, lane Minh)

State of play: E1 is complete, 6 runs (fsl_official and erm, seeds 2022 to 2024, 4,000 steps, two Tesla T4, 36 to 38 minutes per run, all exit code 0, box_key_count 103,797). The result is negative and should be read as such.

- In-domain SynthASpoof test is saturated: AUC 0.9999 (fsl_official) and 1.0000 (erm), difference -0.0001, CI [-0.0003, -0.0000] (bootstrap) and [-0.0004, +0.0003] (over seeds).
- Cross-domain AUC is below chance for both models: Unidata/Axon 0.406 (fsl_official) and 0.431 (erm); NUAA 0.202 and 0.286. A model trained only on synthetic faces ranks real spoofs below real faces. The earlier 24-run probe by Nguyên (`lanes/nguyen/synthaspoof_reference/`) reports the same range on Unidata/Axon (0.385 to 0.429), so this is not a pipeline slip in the M3 launch.
- FSL official versus ERM: no detectable difference on any split or stratum (all CIs contain 0). With 3 seeds and 137 Unidata/Axon items the test cannot show a small difference either way; it does not show equality.
- Unidata/Axon mixes video frames and still images, and Nguyên found real-face video frames score as more spoof-like than selfies in 24 of 24 runs, so format is a confound for that split. The `image_only` and `video_only` rows are given for that reason.
- Aggregator note: Axon 3D mannequin has 10 file names that occur twice (two folders); runs were checked to list items in the same order, so the n-th repeat is paired with the n-th repeat (`aggregate_m4.py`).
- Thresholds are chosen on SynthASpoof dev, which is saturated, so HTER on the cross-domain splits (about 0.50 to 0.58) mostly shows threshold transfer failure, not ranking quality.

# M4: FSL official minus ERM (checkpoint `final`)

Primary: Unidata/Axon and NUAA cross-domain AUC. SynthASpoof test is secondary. Three seeds (2022–2024), 4,000 steps each; thresholds are selected on SynthASpoof dev.

AUC difference X - control, 95% two-level paired bootstrap (seed + image), 2000 draws, samples paired by key. Positive = FSL has higher AUC.

A difference is claimed only when both the bootstrap CI and the paired t CI over seeds exclude 0.

| Comparison | Split | Stratum | Seeds | Live/Spoof | Per-seed diff | Mean diff | 95% CI bootstrap | 95% CI t | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| fsl_official_minus_erm | test | all | 3 | 3750/11811 | -0.000, -0.000, -0.000 | -0.0001 | [-0.0003, -0.0000] | [-0.0004, +0.0003] | no detectable difference |
| fsl_official_minus_erm | crossdata_unidata_axon | all | 3 | 75/62 | -0.013, -0.069, +0.007 | -0.0250 | [-0.0845, +0.0314] | [-0.1232, +0.0733] | no detectable difference |
| fsl_official_minus_erm | crossdata_unidata_axon | image_only | 3 | 40/20 | +0.034, +0.031, +0.089 | +0.0512 | [-0.0354, +0.1382] | [-0.0295, +0.1320] | no detectable difference |
| fsl_official_minus_erm | crossdata_unidata_axon | video_only | 3 | 35/42 | -0.044, -0.077, -0.014 | -0.0447 | [-0.0999, +0.0066] | [-0.1233, +0.0340] | no detectable difference |
| fsl_official_minus_erm | crossdata_nuaa | all | 3 | 3362/5761 | -0.035, +0.037, -0.252 | -0.0835 | [-0.2489, +0.0339] | [-0.4570, +0.2901] | no detectable difference |

Per-configuration AUC (mean ± SD over seeds):

| Config | test | crossdata_unidata_axon | crossdata_nuaa |
|---|---|---|---|
| erm | 1.0000 ± 0.0000 | 0.4311 ± 0.0162 | 0.2858 ± 0.1211 |
| fsl_official | 0.9999 ± 0.0001 | 0.4061 ± 0.0273 | 0.2023 ± 0.0460 |

HTER and worst-case APCER at the dev-selected threshold (mean ± SD):

| Model | Split | HTER | Worst-case APCER |
|---|---|---:|---:|
| erm | test | 0.0006 ± 0.0005 | 0.0019 ± 0.0029 |
| erm | crossdata_unidata_axon | 0.5339 ± 0.0312 | 0.8519 ± 0.0642 |
| erm | crossdata_nuaa | 0.5015 ± 0.0021 | 0.0030 ± 0.0042 |
| fsl_official | test | 0.0021 ± 0.0027 | 0.0234 ± 0.0315 |
| fsl_official | crossdata_unidata_axon | 0.5757 ± 0.0452 | 1.0000 ± 0.0000 |
| fsl_official | crossdata_nuaa | 0.5027 ± 0.0047 | 0.0055 ± 0.0095 |
