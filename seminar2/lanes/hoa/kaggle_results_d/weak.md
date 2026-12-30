| method | AUC weak-4 | AUC all-14 | spoof accepted @5% live rejected |
|---|---|---|---|
| V0 full | 0.8431 | 0.9260 | 0.296 |
| E-crop (primary: min) | 0.8745 | 0.9336 | 0.267 |
| E-crop (secondary: mean) | 0.8731 | 0.9348 | 0.275 |
| V23 (primary: full) | 0.8301 | 0.9048 | 0.315 |
| V23 + crop min (reported only) | 0.8632 | 0.9142 | 0.298 |

| method - V0 | weak-4 diff [95% CI] | all-14 diff [95% CI] | types won (of 14) | W1 | W2 |
|---|---|---|---|---|---|
| E-crop (primary: min) | +0.0313 [+0.021, +0.042] | +0.0077 [+0.004, +0.011] | 10 | PASS | PASS |
| E-crop (secondary: mean) | +0.0300 [+0.021, +0.040] | +0.0088 [+0.006, +0.012] | 11 | FAIL | PASS |
| V23 (primary: full) | -0.0131 [-0.036, +0.012] | -0.0211 [-0.030, -0.013] | 7 | FAIL | FAIL |
| V23 + crop min (reported only) | +0.0201 [-0.003, +0.044] | -0.0117 [-0.021, -0.003] | 9 | FAIL | FAIL |

per type AUC: V0 full | V0 crop-min | V0 crop-mean | V23 full
*Makeup_Cosmetic          0.897 0.924 0.921 0.836
 Makeup_Impersonation     0.996 0.995 0.995 0.994
*Makeup_Obfuscation       0.870 0.891 0.894 0.942
 Mannequin                0.949 0.956 0.957 0.966
 Mask_HalfMask            0.982 0.981 0.983 0.946
 Mask_PaperMask           0.994 0.996 0.996 0.995
*Mask_TransparentMask     0.781 0.836 0.831 0.742
 Paper                    0.961 0.970 0.973 0.937
 Partial_Eye              0.980 0.989 0.989 0.991
 Partial_FunnyeyeGlasses  0.807 0.752 0.769 0.590
 Partial_Mouth            0.990 0.994 0.992 0.992
 Partial_PaperGlasses     0.950 0.958 0.961 0.953
*Replay                   0.824 0.847 0.847 0.800
 Silicone                 0.982 0.981 0.979 0.985
