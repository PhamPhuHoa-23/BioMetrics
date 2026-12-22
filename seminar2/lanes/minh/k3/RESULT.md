# K3 result: single-component ablation on the official code (2026-12-22)

State of play: all 15 runs finished (`vkhoinguyen/bm-k3-ablation`, rev 25baff2, two Tesla T4, 4.66 h wall, every run exit code 0 and 4,000 steps). Removing any one of the four FSL parts changes nothing we can detect, in-domain or cross-domain. This is a negative result and should be read as one.

## What was run

Five configurations x seeds 2022 to 2024, same protocol as E1 (identity-disjoint 70/15/15 split, ImageNet ResNet-18 weights, MTCNN boxes 103,797 keys, dev-EER threshold, final checkpoint): `fsl_official` (control, same kernel), `_nolf` (lambda_lf 0, no patch-wise reconstruction loss), `_notri` (lambda_triplet 0), `_nodfm` (DFM off), `_nosim` (SIM off). Switches: `seminar2/lanes/kiet/patches/ablation_switches.py` on a fresh clone of UniDefense 6213c4e. Pre-registration: `seminar2/lanes/kiet/ablation/PREREG.md` (amendments 12-17, 12-18, 12-20).

## Numbers (from `summary.json`, `hter.json`; tables `TABLE.md`, all in `seminar2/lanes/minh/k3/`)

Commands: `python seminar2/lanes/kiet/ablation/aggregate_k3.py seminar2/lanes/minh/k3/runs/fsl_official*_s20* --checkpoint final --control fsl_official --json-out seminar2/lanes/minh/k3/summary.json --md-out seminar2/lanes/minh/k3/TABLE.md` (Kiệt's aggregator, read only) and `python seminar2/lanes/minh/hter_table.py seminar2/lanes/minh/k3/runs/*_s20* --json-out seminar2/lanes/minh/k3/hter.json`. Kept in lane Minh because Minh launched the kernel and TASKS.md rule 2 keeps each member to their own folder; Kiệt's K4 write-up can cite these files.

- In-domain SynthASpoof test is saturated for every configuration: AUC 0.9999 to 1.0000, HTER 0.14 % to 0.27 %. A drop could not show here.
- Cross-domain AUC, control: Unidata/Axon 0.408 +- 0.010, NUAA 0.205 +- 0.061, both below chance as in E1.
- Paired difference (configuration minus control), 20 comparisons across splits and strata: all 20 "no detectable difference" (both the two-level bootstrap CI and the t CI over seeds contain 0). The largest mean shift is `_nolf` on Unidata/Axon, +0.050, bootstrap CI [-0.014, +0.119]; it points upward but the interval includes 0.
- Cross-domain HTER sits at 51 % to 57 % for all configurations because the threshold comes from a saturated dev set; it says nothing about ranking.

## How to read it

- The noise floor is larger than any effect here. The same code and seed in three different kernels (E1, K3, H3) gives `fsl_official` AUC that moves up to 0.093 on Unidata/Axon and 0.085 on NUAA (mean same-seed gap 0.046 and 0.038; `seminar2/lanes/minh/h3/replicate_gap.json`). The training script sets no deterministic cuDNN flags, so GPU non-determinism alone produces gaps of this size. Every K3 mean difference is inside that range.
- The paper (Table 4) reports that each part lowers HTER on OCIM. Our setting differs in the way that matters: one synthetic source, a saturated in-domain task, and target sets where both models rank below chance. With nothing to learn beyond the source, there is no gap for DFM, SIM or the loss terms to close. This does not show the parts are useless on multi-source OCIM; it shows the claim does not transfer to a single synthetic source.
- Three seeds and 137 Unidata/Axon items cannot detect a small effect, so "no detectable difference" is not equality.

## Not run

E2 in the report (all three parts off at once) was not part of K3 and stays open.
