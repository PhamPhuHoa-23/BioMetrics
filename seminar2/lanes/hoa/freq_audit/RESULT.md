# H2: frequency shortcut audit (Algorithm 1) on E1 seed 2022

Kernel `vkhoinguyen/bm-h2q3-audit` (2 × Tesla T4, 51 min, UniDefense 6213c4e, repo rev a313ff8), script `seminar2/lanes/minh/audit_h2q3.py`. Checkpoints: E1 seed 2022, final step, `fsl_official` and `erm`. Source: 500 SynthASpoof test images (80% spoof). Grid: 16 × 16 cells of 16 × 16 FFT bins after fftshift (256 bands; DC sits in cell row 8, col 8). τ = 0.90 absolute source AUC. All numbers below are in `h2_q3.json`.

## Sanity checks

- Round trip (FFT with every band kept): AUC difference 0.0; largest score change 6e-7 (fsl) and 2e-6 (erm). The filter itself does not change the model's output.
- Clean source AUC is 1.0 for both models.

## Results

| | fsl_official | erm |
|---|---|---|
| k* (fewest top bands reaching source AUC ≥ 0.90) | 8 | 22 |
| R = k*/256 | 3.1% | 8.6% |
| S of the top cell | 0.116 (cell 8,8) | 0.0069 (cell 7,7) |
| share of positive S in the central 3 × 3 cells | 88% | 77% |
| source AUC with the top 1 band only | 0.732 | 0.653 |
| NUAA AUC, clean / dominant bands only | 0.178 / 0.179 | 0.213 / 0.190 |
| Unidata/Axon AUC, clean / dominant bands only | 0.405 / 0.388 | 0.417 / 0.422 |
| same-k random bands, NUAA (2 draws) | 0.250, 0.224 | 0.893, 0.559 |
| same-k random bands, Unidata/Axon (2 draws) | 0.552, 0.328 | 0.492, 0.397 |

Figure: `freq_shortcut_S.png`.

## Reading

1. Both models decide from the lowest frequencies. FSL relies on a single cell much more than ERM: removing that cell raises its loss by 0.116, about 17 times ERM's largest value. FSL reaches the 0.90 source AUC with 8 cells, ERM needs 22.
2. With only the dominant bands kept, cross-domain AUC stays where it was (for example FSL on NUAA: 0.178 → 0.179). The low-frequency content alone is enough to reproduce the cross-domain failure.
3. This goes against the paper's claim that FSL lowers frequency-shortcut reliance. On this measure FSL is more concentrated than ERM, not less.

## Limits (state these whenever the result is quoted)

- One seed, 500 source images, one τ. Not a 3-seed result.
- S is the loss increase when a cell is removed and is not scaled by the energy the cell holds. Low-frequency cells hold most of the image energy, so part of the central peak comes from that energy alone. A per-band energy-matched control has not been run.
- The random same-k control has only 2 draws and they spread widely (ERM on NUAA: 0.893 and 0.559). It cannot tell whether "dominant only" differs from "any k bands".
- Cross-domain AUCs are below 0.5 in every condition, so a change in them is hard to read (see `seminar2/notes/error_analysis_e1.md`).
