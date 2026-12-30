V0 mean AUC 0.919; fused FNO multigrid 0.946; V0 ensemble 0.933; seed-ensemble G64 0.946; CNN multigrid 0.932

| difference | point | 95% CI |
|---|---|---|
| fno_mg - V0 | +0.0272 | [+0.009, +0.050] |
| fno_mg - V0 ensemble | +0.0134 | [-0.005, +0.037] |
| fno_mg - seed-ensemble(G64) | +0.0001 | [-0.001, +0.001] |
| fno_mg - cnn_mg | +0.0139 | [+0.007, +0.021] |
| V0 ensemble - V0 | +0.0137 | [+0.011, +0.017] |
| seed-ensemble(G64) - V0 | +0.0271 | [+0.008, +0.050] |
| cnn_mg - V0 | +0.0132 | [-0.007, +0.036] |
| profile(exploratory) - V0 | +0.0167 | [-0.002, +0.040] |

per fold FNO multigrid - V0 (Replay, Paper, Mannequin): +0.041, +0.010, +0.031
alone AUC: fno_mg alone 0.867, fno G64 alone (mean of seeds) 0.854, cnn_mg alone 0.812
Criteria: T1=PASS, T2=FAIL, T3=FAIL, T4=PASS
