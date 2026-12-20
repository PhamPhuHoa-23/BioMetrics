# Q3: does the FSL score of one image depend on the rest of the batch?

Same kernel as H2 (`vkhoinguyen/bm-h2q3-audit`, E1 seed 2022 final checkpoints). 96 SynthASpoof test images, each scored once in a batch of 96 and once alone (batch 1), model in eval mode. Numbers: `q3_batch.json`.

| | fsl_official | erm |
|---|---|---|
| largest score change, batch 96 vs batch 1 | 0.147 | 1.0e-8 |
| mean score change | 0.0021 | 3.6e-10 |
| Spearman rank correlation | 0.980 | 1.000 |
| decisions flipped at the dev threshold | 0 of 96 | 0 of 96 |

ERM scores do not depend on the batch, as expected in eval mode. FSL scores do: one image moved by 0.147. The cause found in the code is SIM normalising by the maximum over the whole batch (`style_resi / style_resi.max()`, `docs/UniDefense/model/fsl.py:256`). On this batch no decision flipped, so the effect is real but small on in-domain data. It matters for deployment, where one face is scored at a time, and for any reported number that depends on test batch size. The fix to test is a per-sample maximum (H3 candidate 1 in `seminar2/notes/survey_h3_candidates.md`).

Limits: one seed, one batch of 96, in-domain images only; the AUC fields are empty because this subset is not scored for AUC.
