# K3: each configuration minus `fsl_official` (checkpoint `final`)

AUC difference X - control, 95% two-level paired bootstrap (seed + image), 2000 draws, samples paired by key. Negative = removing the component lowers AUC.

A difference is claimed only when both the bootstrap CI and the paired t CI over seeds exclude 0.

| Comparison | Split | Stratum | Seeds | Live/Spoof | Per-seed diff | Mean diff | 95% CI bootstrap | 95% CI t | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| fsl_simps_minus_fsl_official | test | all | 3 | 3750/11811 | +0.002, +0.000, +0.000 | +0.0006 | [+0.0000, +0.0014] | [-0.0015, +0.0027] | no detectable difference |
| fsl_simps_minus_fsl_official | crossdata_unidata_axon | all | 3 | 75/62 | -0.021, +0.116, +0.088 | +0.0610 | [-0.0236, +0.1375] | [-0.1184, +0.2404] | no detectable difference |
| fsl_simps_minus_fsl_official | crossdata_unidata_axon | image_only | 3 | 40/20 | -0.047, +0.060, +0.249 | +0.0871 | [-0.0863, +0.2597] | [-0.2855, +0.4597] | no detectable difference |
| fsl_simps_minus_fsl_official | crossdata_unidata_axon | video_only | 3 | 35/42 | +0.014, +0.108, +0.022 | +0.0478 | [-0.0176, +0.1194] | [-0.0823, +0.1780] | no detectable difference |
| fsl_simps_minus_fsl_official | crossdata_nuaa | all | 3 | 3362/5761 | +0.053, -0.001, -0.014 | +0.0127 | [-0.0128, +0.0519] | [-0.0748, +0.1001] | no detectable difference |

Per-configuration AUC (mean ± SD over seeds):

| Config | test | crossdata_unidata_axon | crossdata_nuaa |
|---|---|---|---|
| fsl_official | 0.9993 ± 0.0008 | 0.4038 ± 0.0659 | 0.1840 ± 0.0118 |
| fsl_simps | 0.9999 ± 0.0002 | 0.4648 ± 0.0433 | 0.1967 ± 0.0469 |
