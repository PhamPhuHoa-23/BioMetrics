# K3: each configuration minus `fsl_official` (checkpoint `final`)

AUC difference X - control, 95% two-level paired bootstrap (seed + image), 2000 draws, samples paired by key. Negative = removing the component lowers AUC.

A difference is claimed only when both the bootstrap CI and the paired t CI over seeds exclude 0.

| Comparison | Split | Stratum | Seeds | Live/Spoof | Per-seed diff | Mean diff | 95% CI bootstrap | 95% CI t | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| fsl_lite_minus_fsl_official | test | all | 3 | 3750/11811 | +0.000, +0.000, +0.000 | +0.0000 | [-0.0000, +0.0000] | [-0.0000, +0.0000] | no detectable difference |
| fsl_lite_minus_fsl_official | crossdata_unidata_axon | all | 3 | 75/62 | +0.010, -0.060, -0.086 | -0.0454 | [-0.1019, +0.0175] | [-0.1691, +0.0784] | no detectable difference |
| fsl_lite_minus_fsl_official | crossdata_unidata_axon | image_only | 3 | 40/20 | -0.070, -0.157, +0.004 | -0.0746 | [-0.1819, +0.0238] | [-0.2751, +0.1260] | no detectable difference |
| fsl_lite_minus_fsl_official | crossdata_unidata_axon | video_only | 3 | 35/42 | +0.092, +0.037, -0.111 | +0.0061 | [-0.1032, +0.1043] | [-0.2545, +0.2668] | no detectable difference |
| fsl_lite_minus_fsl_official | crossdata_nuaa | all | 3 | 3362/5761 | -0.029, -0.045, +0.030 | -0.0146 | [-0.0446, +0.0295] | [-0.1133, +0.0841] | no detectable difference |

Per-configuration AUC (mean ± SD over seeds):

| Config | test | crossdata_unidata_axon | crossdata_nuaa |
|---|---|---|---|
| fsl_lite | 1.0000 ± 0.0000 | 0.3823 ± 0.0433 | 0.1860 ± 0.0295 |
| fsl_official | 1.0000 ± 0.0000 | 0.4277 ± 0.0176 | 0.2007 ± 0.0116 |
