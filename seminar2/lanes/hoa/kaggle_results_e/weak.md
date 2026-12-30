| method | AUC weak-4 | AUC all-14 | spoof accepted @5% live rejected |
|---|---|---|---|
| V0 full | 0.8039 | 0.9013 | 0.326 |
| E-crop (primary: min) | 0.8455 | 0.9157 | 0.286 |
| E-crop (secondary: mean) | 0.8483 | 0.9169 | 0.293 |
| control: flip | 0.8202 | 0.9073 | 0.319 |

| method - V0 | weak-4 diff [95% CI] | all-14 diff [95% CI] | types won (of 14) | W1 | W2 |
|---|---|---|---|---|---|
| E-crop (primary: min) | +0.0416 [+0.027, +0.055] | +0.0145 [+0.010, +0.019] | 11 | PASS | PASS |
| E-crop (secondary: mean) | +0.0444 [+0.032, +0.057] | +0.0156 [+0.012, +0.020] | 12 | PASS | PASS |
| control: flip | +0.0163 [+0.006, +0.027] | +0.0061 [+0.003, +0.009] | 10 | FAIL | PASS |

per type AUC: V0 full | V0 crop-min | V0 crop-mean | V23 full
*Makeup_Cosmetic          0.865 0.890 0.895
 Makeup_Impersonation     0.993 0.994 0.993
*Makeup_Obfuscation       0.781 0.817 0.836
 Mannequin                0.849 0.892 0.880
 Mask_HalfMask            0.971 0.979 0.980
 Mask_PaperMask           0.999 0.999 0.999
*Mask_TransparentMask     0.683 0.766 0.756
 Paper                    0.949 0.961 0.964
 Partial_Eye              0.995 0.995 0.997
 Partial_FunnyeyeGlasses  0.727 0.691 0.702
 Partial_Mouth            0.987 0.991 0.987
 Partial_PaperGlasses     0.943 0.948 0.953
*Replay                   0.886 0.908 0.906
 Silicone                 0.988 0.987 0.988
E3 crop-min - flip on weak-4: +0.0253 [+0.010, +0.039] -> PASS

