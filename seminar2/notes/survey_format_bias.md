# Survey: format bias and synthetic-only training in face PAD

Context: error analysis of E1 ([error_analysis_e1.md](error_analysis_e1.md)) found real live video frames scored as spoof and A4 prints scored as live, with cross-domain AUC below 0.5. This note collects what the literature says about that pattern. Labels: **read** = abstract or relevant section opened by the lookup agent on 2026-12-20; **partial** = only the abstract or a secondary source was seen. Nothing here is a result of ours.

## What the literature supports

| claim | source | status |
|---|---|---|
| SynthASpoof is the first large synthetic PAD set; models trained on it generalise to real data only partly | Fang et al., SynthASpoof, arXiv 2303.02660 | read |
| Models trained only on synthetic data stay well below real-data models on CASIA and similar sets | SynFacePAD, arXiv 2311.05336 | read |
| PAD models largely learn recapture artefacts; SynthASpoof-trained models reach 81.02% mean AUC on MCIO | "Tomatoes, Potatoes, and Onions", arXiv 2608.21455 (repo gurayozgur/TPO) | read, strongest source |
| Low capture quality is read as spoof across datasets (Idiap 480p vs Oulu 1080p) | Adaptive Transformers for few-shot cross-domain FAS, arXiv 2203.12175 | read |
| Foundation-model PAD is near perfect in-domain and degrades strongly under shift | Foundation Models for Face PAD, arXiv 2607.26993 | partial |
| Synthetic augmentation of attacks helps cross-domain | DiffFAS (ECCV 2024) arXiv 2409.08572; CF-PAD arXiv 2308.14551 | partial |
| Normalisation choice (BN vs IN) and style/content separation matter for domain shift | ANRL arXiv 2108.02667; SSAN arXiv 2203.05340 | partial |
| Test-time adaptation of statistics helps cross-domain FAS | TTDG arXiv 2403.19334; 3A-TTA (BMVC 2023) | partial |
| Compression artefacts alone can flip a forensic detector | "Fake or JPEG?", arXiv 2403.17608 (deepfake detection, adjacent field) | read |

## What we did not find

No FAS paper reports (a) bona fide video frames scored as spoof while bona fide stills are not, (b) cross-domain AUC below 0.5 explained by format, or (c) the effect of test-batch BatchNorm statistics on FAS scores. Our error analysis is therefore a measurement, not a replication of a known effect, and must be worded as a hypothesis.

## Reading for our results

The format hypothesis (recapture or compression cues decide the score) agrees with TPO and arXiv 2203.12175: live video frames in Unidata/Axon are compressed and lower in quality, so a model that learned "recapture = spoof" from SynthASpoof flags them. A4 prints scored live fit the same reading: a flat print photographed once carries fewer recapture cues than a screen replay. Print is only 3.7% of SynthASpoof training images, which may add to it.

## Cheap checks, in order of cost (none run yet)

1. Report AUC and HTER at the target-domain EER threshold next to the dev-threshold numbers, so a saturated or inverted score scale is visible.
2. Re-encode SynthASpoof test stills with JPEG (q 30, 50, 70) and H.264; if the live score moves toward spoof, the format hypothesis gains support.
3. Score the Unidata/Axon set with BatchNorm in eval mode versus batches drawn from one source; a change marks batch dependence (links to Q3 and SIM `.max()` over the batch at `docs/UniDefense/model/fsl.py:256`).

Each needs a pre-registered gate before it runs (see [survey_h3_candidates.md](survey_h3_candidates.md)).
