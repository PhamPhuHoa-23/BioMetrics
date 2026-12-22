# Post-hoc study: execution note (Minh, 2026-12-22 10:42 VN, before any kernel of this run)

The pre-registration `seminar2/results/posthoc_20261217/PREREG.md` is adopted **unchanged**: same methods
(a1 threshold recalibration, a2 AdaBN, a2-all, b one-class fusion), same draws (k in {5, 10}, 10 draws, enrollment
items never scored), same endpoints P1 to P3, same decision rule and bootstrap. The code `seminar2/posthoc/`
(core.py, analyze.py, kaggle/build.py, kaggle/posthoc_main.py) is used as handed over, not edited; its 14 unit tests
pass on the Mac (`python3 -m pytest seminar2/posthoc/test_posthoc.py`, 14 passed, 2026-12-22).

## Amendments needed to make it runnable (execution only, no change of protocol)

1. **Checkpoint source.** PREREG names the private Kaggle dataset `trunkdabest/biometrics-s2-nuaa-allseeds-ckpt`.
   `kaggle_pool.py datasets` shows that no account of the pool can read it, and the GitHub Release
   `checkpoints-nuaa-20261113` is in a private repository (404 without a token, and no token may be baked into a
   kernel). The 12 checkpoints are therefore taken from the training outputs on the Mac, which are the files the
   Release was built from (`seminar2/results/nuaa_v2_20261112` for seed 2022, `seminar2/results/nuaa_seeds_20261113`
   for seeds 2025 to 2029; names `fsl_nuaa_best_s<seed>.bin` and `erm_nuaa_best_s<seed>.bin`), and uploaded as a
   private Kaggle dataset under one of the five pool accounts. Their SHA-256 are recorded in `ckpt_sha256.txt`. The
   Release hashes cannot be fetched from here, so the identity is checked indirectly: the plain-arm item scores of
   the new kernel must reproduce the earlier cross-data run (`seminar2/results/crossdata_allseeds_20261113/
   crossdata_results.json`, same 137 items) before any adapted result is read; a mismatch is reported in RESULT.md
   and the plain arm is then the reference of this study, not the old one.
2. **Models.** 6 seeds (2022, 2025 to 2029) x {FSL, ResNet-18 ("erm")}, "best" checkpoints only = 12 checkpoints, as in
   PREREG. Ablation checkpoints (fslk4, fslnolf) of the same seeds are not included.
3. **Kernel.** One CPU kernel for all 12 checkpoints (`BUDGET_H` 10.5 h guard of the builder), internet on (git
   clone of UniDefense at the commit pinned by the kernel, pip, gdown for NUAA). NUAA Drive id read from the
   gitignored `seminar2/data/.nuaa_drive_id`; the built `kernel.py` holds it and is built outside the repository,
   never committed. Unidata and Axon sources are the five Kaggle datasets listed in `build.py`.
4. **Account.** Pushed by `kaggle_pool.py push --prefer chiboiz,chinguyentran,huynhthitrang,loanothyphng --exclude
   vkhoinguyen` (its sessions are kept for GPU runs). `trunkdabest` cannot be authenticated from this machine, so its
   earlier kernel `bm-ph-fsl-a` (2 checkpoints, never analysed) is not used; this run replaces it and is complete on
   its own.

## Additional reading rule asked by the coordinator (descriptive, on top of PREREG, no new test)

For each method (a1, a2, b) and each family, per-seed BPCER and worst-case APCER before (plain) and after are reported
as mean +/- SD over the 6 seeds. "Success" in the coordinator sense = mean BPCER drops and mean worst-case APCER does
not rise. This is stated next to, never instead of, the PREREG verdicts (CI-based, ACER / AUC endpoints). Where the two
disagree, both are shown. The threshold of the plain arm is the NUAA reference EER threshold, so "before" BPCER on the
new camera is the number the deployment story starts from.

## Stop rule

If the kernel cannot run inside about 2.5 h of work (data access denied, repeated errors), RESULT.md states what
blocked it and no number is invented.
