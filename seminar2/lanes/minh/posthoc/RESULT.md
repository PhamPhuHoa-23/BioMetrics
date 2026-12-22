# Post-hoc calibration study: result (Minh lane, 2026-12-22)

**Status: not run. No number exists yet.** `\posthocBefore` and `\posthocAfter` in `final/report/numbers.tex` must stay
unfilled. The study is blocked on compute access, not on code: every step up to the push is ready.

## What blocks it

The study needs a CPU kernel with **internet on**, because the kernel fetches NUAA from the official Drive archive
(the PREREG forbids staging NUAA images anywhere else), clones UniDefense and installs `timm` and `facenet-pytorch`.

| Check (2026-12-22) | Result |
|---|---|
| `huynhthitrang`, `loanothyphng` | Kaggle API answers "Authentication required": their tokens do not work from this Mac, so they cannot push or read anything |
| `chiboiz`, `chinguyentran` | Authenticate, CPU only, but `pool_inventory.json` records `internet: false` (kernel DNS failed with `enable_internet true`, 2026-10-27; the accounts lack phone verification, `ACCOUNT_CAPABILITIES.md`). `kaggle_pool.py push` therefore refuses an internet kernel for them: output "no account accepted the kernel", dry run and real run |
| `vkhoinguyen` | The only authenticating account with internet (its `bm-ph-nuaa-audit` fetched NUAA on 2026-12-20), but it is excluded by the coordinator because its sessions are reserved for GPU runs |
| `trunkdabest` (owner of the checkpoint dataset and of the earlier `bm-ph-fsl-a`) | does not authenticate from this Mac, so that kernel's output (2 checkpoints, never analysed) cannot be pulled either |
| Checkpoint dataset `trunkdabest/biometrics-s2-nuaa-allseeds-ckpt` | `kaggle_pool.py datasets`: no account can read it |
| GitHub Release `checkpoints-nuaa-20261113` | repository private (404 without a token) and the local `gh` token is invalid; no token is baked into a kernel |
| Public `aleksandrpikul222/nuaaaa` as a NUAA substitute | contains only `raw/ClientRaw` and `raw/ImposterRaw` frames, no `Detectedface` crops and no official `client_*_face.txt` lists; not the PREREG data, not used |

Working around this would mean either staging NUAA images in a Kaggle dataset (against the PREREG design and the NUAA
terms) or using `vkhoinguyen` against the coordinator's instruction. Neither was done.

## What is ready

- `PREREG_NOTE.md` (commit 32c2203): PREREG adopted unchanged, execution amendments dated 2026-12-22 before any run.
- 14/14 unit tests of `seminar2/posthoc/test_posthoc.py` pass on the Mac.
- The 12 "best" checkpoints (FSL and ResNet-18, seeds 2022, 2025 to 2029) are staged as the private Kaggle dataset
  `chiboiz/bm-ph-ckpt-12` (about 560 MB, hashes in `ckpt_sha256.txt`). It is readable only by `chiboiz`, so the kernel
  must run on `chiboiz`, or the dataset must be copied to an internet-capable account.
- Two kernels (FSL, ResNet-18; 6 checkpoints each, so each finishes inside the session limit) were built outside the
  repository with the unmodified `seminar2/posthoc/kaggle/build.py` and are not pushed:

```
python3 seminar2/posthoc/kaggle/build.py <OUTDIR_OUTSIDE_REPO>/k_fsl --posthoc --owner <ACCOUNT> --slug bm-ph-minh-fsl \
  --nuaa-id-file seminar2/data/.nuaa_drive_id --ckpt-dataset <ACCOUNT>/bm-ph-ckpt-12 --budget-h 9 \
  --models fsl_nuaa_best_s2022,fsl_nuaa_best_s2025,fsl_nuaa_best_s2026,fsl_nuaa_best_s2027,fsl_nuaa_best_s2028,fsl_nuaa_best_s2029
(same with erm_nuaa_best_* and slug bm-ph-minh-erm)
python3 ~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py push <dir> --prefer <ACCOUNT> --require-dataset <ACCOUNT>/bm-ph-ckpt-12
python3 seminar2/posthoc/analyze.py seminar2/lanes/minh/posthoc/out
```

## Unblock options (one needed)

1. Allow one CPU kernel on `vkhoinguyen` (it has internet; the study is CPU only and needs one session for a few hours),
   after copying `bm-ph-ckpt-12` to that account.
2. Phone-verify `chiboiz` (or `chinguyentran`) at kaggle.com/settings, so internet works there; the dataset is already on `chiboiz`.
3. Regenerate the tokens of `huynhthitrang` and `loanothyphng` if they are phone-verified.

## Pre-registered reading, unchanged for when numbers exist

Per method (threshold recalibration, AdaBN, one-class) and per family: BPCER and worst-case APCER before and after,
mean and SD over the 6 seeds; success in the coordinator sense = BPCER drops and worst-case APCER does not rise,
shown beside the PREREG CI verdicts (P1 to P3). Before reading any adapted number, the plain arm must reproduce
`seminar2/results/crossdata_allseeds_20261113/crossdata_results.json` item scores, which also verifies the checkpoint copies.
