AUC of the final checkpoint, frame level, held-out attack type vs live (mean +- sample sd over 3 seeds)

| Variant | Replay | Paper | Mannequin | Mean |
|---|---|---|---|---|
| V0 | 0.885 +- 0.025 | 0.942 +- 0.018 | 0.929 +- 0.032 | 0.919 |
| V10 | 0.857 +- 0.006 | 0.927 +- 0.016 | 0.945 +- 0.015 | 0.910 |

Paired V10 - V0 (9 pairs, same fold and seed): mean -0.0089, sd 0.0286, se 0.0095, wins 4/9

V10 learned filter |W| by |f| ring (cycles per image on the 128x128 stem map), mean over 9 runs. Initial value everywhere = 0.501:
| ring | 0-4 | 4-8 | 8-16 | 16-32 | 32-48 | 48-64 | 64-91 |
|---|---|---|---|---|---|---|---|
| mean |W| | 0.512 | 0.515 | 0.512 | 0.514 | 0.514 | 0.514 | 0.513 |

Mean |mix weight| (starts at 0): 0.0027
