# K3: each configuration minus `fsl_official_nodfm` (checkpoint `final`)

AUC difference X - control, 95% two-level paired bootstrap (seed + image), 300 draws, samples paired by key. Negative = removing the component lowers AUC.

A difference is claimed only when both the bootstrap CI and the paired t CI over seeds exclude 0.

| Comparison | Split | Stratum | Seeds | Live/Spoof | Per-seed diff | Mean diff | 95% CI bootstrap | 95% CI t | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| fsl_official_nolf_minus_fsl_official_nodfm | test | all | 1 | 200/800 | +0.000 | +0.0000 | [-0.0001, +0.0001] | - | one seed: not decidable |
| fsl_official_nolf_minus_fsl_official_nodfm | crossdata_unidata_axon | all | 1 | 20/20 | -0.040 | -0.0400 | [-0.1067, +0.0232] | - | one seed: not decidable |
| fsl_official_nolf_minus_fsl_official_nodfm | crossdata_unidata_axon | video_only | 1 | 10/20 | -0.015 | -0.0150 | [-0.0973, +0.0599] | - | one seed: not decidable |
| fsl_official_nolf_minus_fsl_official_nodfm | crossdata_nuaa | all | 1 | 3362/5761 | -0.024 | -0.0238 | [-0.0282, -0.0186] | - | one seed: not decidable |
| fsl_official_nosim_minus_fsl_official_nodfm | test | all | 1 | 200/800 | +0.000 | +0.0000 | [+0.0000, +0.0001] | - | one seed: not decidable |
| fsl_official_nosim_minus_fsl_official_nodfm | crossdata_unidata_axon | all | 1 | 20/20 | -0.027 | -0.0275 | [-0.2012, +0.1395] | - | one seed: not decidable |
| fsl_official_nosim_minus_fsl_official_nodfm | crossdata_unidata_axon | video_only | 1 | 10/20 | -0.070 | -0.0700 | [-0.2921, +0.1749] | - | one seed: not decidable |
| fsl_official_nosim_minus_fsl_official_nodfm | crossdata_nuaa | all | 1 | 3362/5761 | +0.261 | +0.2609 | [+0.2430, +0.2775] | - | one seed: not decidable |
| fsl_official_notri_minus_fsl_official_nodfm | test | all | 1 | 200/800 | +0.000 | +0.0000 | [+0.0000, +0.0001] | - | one seed: not decidable |
| fsl_official_notri_minus_fsl_official_nodfm | crossdata_unidata_axon | all | 1 | 20/20 | -0.030 | -0.0300 | [-0.1462, +0.0870] | - | one seed: not decidable |
| fsl_official_notri_minus_fsl_official_nodfm | crossdata_unidata_axon | video_only | 1 | 10/20 | -0.040 | -0.0400 | [-0.1771, +0.0959] | - | one seed: not decidable |
| fsl_official_notri_minus_fsl_official_nodfm | crossdata_nuaa | all | 1 | 3362/5761 | -0.098 | -0.0982 | [-0.1021, -0.0943] | - | one seed: not decidable |

Per-configuration AUC (mean ± SD over seeds):

| Config | test | crossdata_unidata_axon | crossdata_nuaa |
|---|---|---|---|
| fsl_official_nodfm | 1.0000 | 0.3550 | 0.3453 |
| fsl_official_nolf | 1.0000 | 0.3150 | 0.3215 |
| fsl_official_nosim | 1.0000 | 0.3275 | 0.6061 |
| fsl_official_notri | 1.0000 | 0.3250 | 0.2470 |
