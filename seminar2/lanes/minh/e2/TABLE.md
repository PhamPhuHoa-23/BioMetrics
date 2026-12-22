# K3: each configuration minus `fsl_base` (checkpoint `final`)

AUC difference X - control, 95% two-level paired bootstrap (seed + image), 2000 draws, samples paired by key. Negative = removing the component lowers AUC.

A difference is claimed only when both the bootstrap CI and the paired t CI over seeds exclude 0.

| Comparison | Split | Stratum | Seeds | Live/Spoof | Per-seed diff | Mean diff | 95% CI bootstrap | 95% CI t | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| fsl_official_minus_fsl_base | test | all | 3 | 3750/11811 | -0.000, -0.000, -0.000 | -0.0000 | [-0.0001, -0.0000] | [-0.0002, +0.0001] | no detectable difference |
| fsl_official_minus_fsl_base | crossdata_unidata_axon | all | 3 | 75/62 | +0.027, -0.093, +0.062 | -0.0014 | [-0.0891, +0.0796] | [-0.2035, +0.2007] | no detectable difference |
| fsl_official_minus_fsl_base | crossdata_unidata_axon | image_only | 3 | 40/20 | +0.116, -0.213, +0.096 | -0.0000 | [-0.2112, +0.1673] | [-0.4579, +0.4579] | no detectable difference |
| fsl_official_minus_fsl_base | crossdata_unidata_axon | video_only | 3 | 35/42 | -0.081, -0.050, +0.084 | -0.0156 | [-0.0978, +0.0878] | [-0.2328, +0.2015] | no detectable difference |
| fsl_official_minus_fsl_base | crossdata_nuaa | all | 3 | 3362/5761 | -0.088, +0.032, -0.051 | -0.0358 | [-0.0873, +0.0318] | [-0.1893, +0.1176] | no detectable difference |

Per-configuration AUC (mean ± SD over seeds):

| Config | test | crossdata_unidata_axon | crossdata_nuaa |
|---|---|---|---|
| fsl_base | 1.0000 ± 0.0000 | 0.4319 ± 0.0440 | 0.1853 ± 0.0465 |
| fsl_official | 1.0000 ± 0.0000 | 0.4305 ± 0.0465 | 0.1494 ± 0.0168 |
