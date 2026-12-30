folds 14 (confirmation 11); seeds per model/fold: V0 [1], V20 [1], V22 [0]

| model | AUC all | AUC confirm | AUC dev | spoof accepted @5% live rejected (all) | @threshold 0 (all) |
|---|---|---|---|---|---|
| V0 | 0.9288 (14) | 0.9272 (11) | 0.9348 (3) | 0.270 | 0.369 |
| V20 | 0.9108 (14) | 0.9160 (11) | 0.8919 (3) | 0.335 | 0.445 |
| V0+fno | 0.9308 (14) | 0.9260 (11) | 0.9483 (3) | 0.325 | - |
| V20+fno | 0.9174 (14) | 0.9147 (11) | 0.9273 (3) | 0.362 | - |
| fno | 0.8069 (14) | 0.7924 (11) | 0.8601 (3) | 0.660 | - |

| test | comparison | folds | diff | 95% CI | folds won |
|---|---|---|---|---|---|
| K1 | V0+fno - V0 (confirm) | 11 | -0.0012 | [-0.013, +0.010] | 3/11 |
| K3 all | V20 - V0 (all) | 14 | -0.0180 | [-0.029, -0.008] | 4/14 |
| K3 confirm | V20 - V0 (confirm) | 11 | -0.0112 | [-0.023, +0.000] | 4/11 |
| K3 dev | V20 - V0 (dev) | 3 | -0.0429 | [-0.070, -0.018] | 0/3 |
| extra | V20+fno - V0 (confirm) | 11 | -0.0125 | [-0.027, +0.003] | 3/11 |
| extra | V0+fno - V0 (all) | 14 | +0.0019 | [-0.007, +0.011] | 4/14 |

per type AUC (mean of seeds): type | V0 | V20 | V0+fno | V20+fno | fno
Makeup_Cosmetic          0.866 0.862 0.854 0.842 0.691
Makeup_Impersonation     0.986 0.952 0.981 0.969 0.883
Makeup_Obfuscation       0.855 0.863 0.815 0.800 0.469
Mannequin                0.976 0.954 0.972 0.959 0.899
Mask_HalfMask            0.983 0.983 0.969 0.967 0.829
Mask_PaperMask           0.999 0.995 0.991 0.990 0.922
Mask_TransparentMask     0.735 0.760 0.826 0.839 0.797
Paper                    0.959 0.947 0.946 0.962 0.845
Partial_Eye              0.990 0.994 0.988 0.989 0.931
Partial_FunnyeyeGlasses  0.934 0.819 0.911 0.833 0.706
Partial_Mouth            0.977 0.965 0.983 0.977 0.921
Partial_PaperGlasses     0.908 0.930 0.919 0.930 0.807
Replay                   0.869 0.775 0.928 0.861 0.837
Silicone                 0.966 0.953 0.949 0.926 0.761
