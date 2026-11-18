# Synthetic check of the TC5 proposal (channel x band dynamic masking)

**Not used in the report any more.** The 2026-11-17 revision of Chapter 5 dropped this experiment and Table 5.1: it is a
logistic regression on FFT band energies of synthetic noise, not the UniDefense network, so it does not test the method.
Kept only as a record of what was tried.

Run (numpy only, a few seconds on CPU):

    python3 toy_dfm.py > toy_result.json

Two-channel synthetic images; a stable spoof cue in one channel, a domain-specific
shortcut artefact in the other that moves to a new frequency band in the target domain.
Logistic regression on per-(channel, band) log FFT energy; 10 seeds; target-domain AUC.
Results are reported in Table 5.1 of the report (Chapter 5). This is a controlled toy,
not evidence about real face data.

Note: on macOS (NumPy 2.x with Accelerate) matmul can emit spurious divide/overflow
RuntimeWarnings. The script asserts all weights are finite and silences these warnings;
outputs are identical with and without the warnings (checked by rerunning and comparing
toy_result.json byte for byte).

## Sensitivity sweep

    python3 sweep.py > sweep_result.json

Shortcut amplitude {0.8, 1.2, 1.6} x stable-cue amplitude {0.25, 0.35, 0.5}, 5 seeds each.
Shortcut in the infrared channel: proposed best in 9/9 configs; colour-only DFM below plain
training in 9/9. Shortcut in the colour channel: colour-only DFM above proposed in 9/9;
proposed above plain training in 8/9.
