AUC of the final checkpoint, frame level, held-out attack type vs live (mean +- sample sd over 3 seeds)

| Variant | Replay | Paper | Mannequin | Mean |
|---|---|---|---|---|
| V0 | 0.885 +- 0.025 | 0.942 +- 0.018 | 0.929 +- 0.032 | 0.919 |
| V12 | 0.853 +- 0.025 | 0.943 +- 0.014 | 0.911 +- 0.005 | 0.902 |

Paired V12 - V0 (9 pairs, same fold and seed): mean -0.0167, sd 0.0259, se 0.0086, wins 3/9

V12 learned filter |W| by |f| ring (cycles per image on the 128x128 stem map), mean over 9 runs. Initial value everywhere = 0.501:
| ring | 0-4 | 4-8 | 8-16 | 16-32 | 32-48 | 48-64 | 64-91 |
|---|---|---|---|---|---|---|---|
| mean |W| | 0.495 | 0.503 | 0.506 | 0.508 | 0.509 | 0.509 | 0.508 |

Mean |mix weight| (V10 starts at 0, V12 at ~0.05 in magnitude): 0.0391
