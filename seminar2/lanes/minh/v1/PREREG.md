# V1 pre-registration: error rates of the demo's face verifier on LFW (written 2026-12-22, before any run)

## Why

The final report needs FMR, FNMR and TAR at a fixed FAR for the face verifier behind the PAD gate, and the numbers of genuine and impostor pairs. The demo (`seminar2/demo/verify.py`) uses InceptionResnetV1 from facenet-pytorch with VGGFace2 weights and a cosine threshold of 0.70 taken from DeepFace, never checked on any data.

## Procedure

- Data: LFW, original images (not funneled), official `pairs.txt` (View 2: 10 folds, 3,000 genuine and 3,000 impostor pairs).
- Code: the demo's own functions, unedited: `infer.make_detector`, `infer.crop_with_face_box`, `verify.face_for_embedding`, `verify.FacenetEmbedder`. Score = cosine similarity of the two embeddings. The PAD gate is not applied (LFW has no attacks).
- An image with no detected face counts as a failure to acquire (FTA). A pair with such an image is excluded from FMR and FNMR and reported separately; FRR and FAR that count these pairs as rejected are also given.

## Reported numbers, fixed now

1. FMR and FNMR at the demo threshold 0.70, with 95 % Clopper-Pearson intervals.
2. EER and AUC over all scored pairs.
3. TAR at FAR 1 % and 0.1 %: the threshold is set on nine folds and applied to the tenth, averaged over ten folds. At 0.1 % the 3,000 impostor pairs give about three errors, so this value is coarse.
4. If FNMR at 0.70 is above 5 % while FMR is below 0.1 %, the report says the borrowed threshold is too strict and gives the cross-validated threshold for FAR 0.1 % as a suggestion. The demo default is not changed in this study.

## Limits stated in advance

LFW is web photos of public figures, not phone selfies. The VGGFace2 training set may share identities with LFW. The pairs within a fold are not independent of each other (images repeat), so the intervals are approximate.
