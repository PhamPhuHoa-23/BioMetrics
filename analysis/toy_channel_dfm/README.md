# Synthetic check of the TC5 proposal (channel x band dynamic masking)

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
