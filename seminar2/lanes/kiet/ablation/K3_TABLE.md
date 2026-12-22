# K3: each configuration minus `fsl_official` (checkpoint `final`)

AUC difference X - control, 95% two-level paired bootstrap (seed + image), 2000 draws, samples paired by key. Negative = removing the component lowers AUC.

A difference is claimed only when both the bootstrap CI and the paired t CI over seeds exclude 0.

| Comparison | Split | Stratum | Seeds | Live/Spoof | Per-seed diff | Mean diff | 95% CI bootstrap | 95% CI t | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| fsl_official_nodfm_minus_fsl_official | test | all | 3 | 3750/11811 | -0.000, +0.000, -0.000 | +0.0000 | [-0.0001, +0.0003] | [-0.0004, +0.0004] | no detectable difference |
| fsl_official_nodfm_minus_fsl_official | crossdata_unidata_axon | all | 3 | 75/62 | -0.001, +0.050, -0.020 | +0.0097 | [-0.0455, +0.0656] | [-0.0802, +0.0996] | no detectable difference |
| fsl_official_nodfm_minus_fsl_official | crossdata_unidata_axon | image_only | 3 | 40/20 | +0.060, -0.130, +0.047 | -0.0075 | [-0.1350, +0.1177] | [-0.2715, +0.2565] | no detectable difference |
| fsl_official_nodfm_minus_fsl_official | crossdata_unidata_axon | video_only | 3 | 35/42 | +0.034, +0.110, -0.044 | +0.0333 | [-0.0517, +0.1176] | [-0.1585, +0.2252] | no detectable difference |
| fsl_official_nodfm_minus_fsl_official | crossdata_nuaa | all | 3 | 3362/5761 | +0.038, -0.078, -0.019 | -0.0197 | [-0.0759, +0.0369] | [-0.1634, +0.1240] | no detectable difference |
| fsl_official_nolf_minus_fsl_official | test | all | 3 | 3750/11811 | -0.000, +0.000, +0.000 | -0.0000 | [-0.0003, +0.0003] | [-0.0006, +0.0006] | no detectable difference |
| fsl_official_nolf_minus_fsl_official | crossdata_unidata_axon | all | 3 | 75/62 | +0.112, +0.015, +0.022 | +0.0496 | [-0.0135, +0.1188] | [-0.0850, +0.1842] | no detectable difference |
| fsl_official_nolf_minus_fsl_official | crossdata_unidata_axon | image_only | 3 | 40/20 | +0.186, -0.203, +0.126 | +0.0367 | [-0.1974, +0.2189] | [-0.4833, +0.5566] | no detectable difference |
| fsl_official_nolf_minus_fsl_official | crossdata_unidata_axon | video_only | 3 | 35/42 | +0.092, +0.061, -0.047 | +0.0351 | [-0.0457, +0.1227] | [-0.1457, +0.2160] | no detectable difference |
| fsl_official_nolf_minus_fsl_official | crossdata_nuaa | all | 3 | 3362/5761 | +0.088, +0.044, -0.032 | +0.0334 | [-0.0314, +0.0875] | [-0.1181, +0.1849] | no detectable difference |
| fsl_official_nosim_minus_fsl_official | test | all | 3 | 3750/11811 | +0.000, +0.000, -0.000 | +0.0001 | [-0.0001, +0.0003] | [-0.0001, +0.0003] | no detectable difference |
| fsl_official_nosim_minus_fsl_official | crossdata_unidata_axon | all | 3 | 75/62 | +0.010, -0.017, +0.094 | +0.0290 | [-0.0387, +0.0985] | [-0.1152, +0.1733] | no detectable difference |
| fsl_official_nosim_minus_fsl_official | crossdata_unidata_axon | image_only | 3 | 40/20 | +0.013, -0.121, +0.176 | +0.0225 | [-0.1285, +0.1720] | [-0.3477, +0.3927] | no detectable difference |
| fsl_official_nosim_minus_fsl_official | crossdata_unidata_axon | video_only | 3 | 35/42 | +0.028, +0.024, +0.059 | +0.0370 | [-0.0205, +0.0887] | [-0.0111, +0.0850] | no detectable difference |
| fsl_official_nosim_minus_fsl_official | crossdata_nuaa | all | 3 | 3362/5761 | +0.033, -0.136, -0.037 | -0.0466 | [-0.1351, +0.0325] | [-0.2576, +0.1644] | no detectable difference |
| fsl_official_notri_minus_fsl_official | test | all | 3 | 3750/11811 | +0.000, +0.000, -0.000 | +0.0001 | [-0.0001, +0.0004] | [-0.0004, +0.0005] | no detectable difference |
| fsl_official_notri_minus_fsl_official | crossdata_unidata_axon | all | 3 | 75/62 | +0.004, +0.069, -0.020 | +0.0175 | [-0.0383, +0.0770] | [-0.0973, +0.1323] | no detectable difference |
| fsl_official_notri_minus_fsl_official | crossdata_unidata_axon | image_only | 3 | 40/20 | +0.059, -0.093, +0.068 | +0.0112 | [-0.1132, +0.1100] | [-0.2122, +0.2347] | no detectable difference |
| fsl_official_notri_minus_fsl_official | crossdata_unidata_axon | video_only | 3 | 35/42 | -0.022, +0.087, -0.018 | +0.0156 | [-0.0473, +0.0904] | [-0.1381, +0.1694] | no detectable difference |
| fsl_official_notri_minus_fsl_official | crossdata_nuaa | all | 3 | 3362/5761 | +0.032, -0.125, -0.040 | -0.0444 | [-0.1236, +0.0310] | [-0.2393, +0.1506] | no detectable difference |

Per-configuration AUC (mean ± SD over seeds):

| Config | test | crossdata_unidata_axon | crossdata_nuaa |
|---|---|---|---|
| fsl_official | 0.9999 ± 0.0001 | 0.4075 ± 0.0099 | 0.2046 ± 0.0606 |
| fsl_official_nodfm | 0.9999 ± 0.0001 | 0.4172 ± 0.0420 | 0.1849 ± 0.0027 |
| fsl_official_nolf | 0.9999 ± 0.0002 | 0.4571 ± 0.0446 | 0.2380 ± 0.0690 |
| fsl_official_nosim | 0.9999 ± 0.0001 | 0.4366 ± 0.0590 | 0.1580 ± 0.0251 |
| fsl_official_notri | 1.0000 ± 0.0001 | 0.4250 ± 0.0520 | 0.1603 ± 0.0182 |
