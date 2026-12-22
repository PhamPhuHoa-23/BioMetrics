# Lane Minh: run record

## M1

Completed against `docs/UniDefense` commit `6213c4e`; see `code_mapping_check.md` for all eight rows and exact source lines.

## M2

Latest instruction, 2026-12-19: Minh requests proceeding with available Kaggle accounts or local compute and without waiting for Hòa. The valid M2 smoke remains necessary to validate the runtime before M3. `vkhoinguyen/bm-minh-t4-device-check` completed with `nvidia-smi -L` showing two Tesla T4 GPUs. All five profiles that authenticated in the account audit returned HTTP 403 when listing the private `chinguyeen/bio-data-synthaspoof-fetch` kernel files; the registered `SynthASpoof.zip` is absent from this project checkout. M2 has not been submitted in this session. Access to the original zip must be granted to a usable account or an authorized local copy restored and its registered hash verified before running.

The first smoke kernel, `minh2duy/bm-minh-smoke`, was queued on 2026-12-18. It was built before the attached Kaggle dataset's filename conversion was checked, and its code only searches for `.json.gz`; the mounted file is `.json`. Treat it as an invalid smoke attempt and do not use it to estimate runtime.

The builder now searches for either suffix and checks the SHA-256 of the decompressed file against the registered local box data before training. The Kaggle-mounted file was downloaded and its decompressed SHA-256 matched the registered source exactly. A rebuilt kernel compiles locally as a single Python source, but could not be pushed or polled on 2026-12-19 because the account-scoped Kaggle CLI returned `Authentication required`.

On 2026-12-19, Kaggle's sign-in page for `minh2duy` reported the selected account as suspended or banned, and its read-only API call returned `Authentication required`. Minh's current account-audit rule classifies accounts that fail the API check as banned/unusable for this work. The account appeal remains the path to restoring the originally assigned M2 account. No M2 rerun or M3 launch was made.

An OAuth check was also attempted for `daosyduyminh` (one of the profiles Minh had selected earlier), but its API check failed and Google's account chooser rendered blank. Do not spend more time on profiles that fail the API check or move this M2 job to another credential while `minh2duy` is restricted.

M2 remains blocked on the appeal/access path for `minh2duy`; M3 additionally requires Hòa's explicit approval.

Minh's account triage on 2026-12-19 tested 33 pool profiles with a read-only API call: 5 responded (`chiboiz`, `chinguyentran`, `huynhthitrang`, `loanothyphng`, `vkhoinguyen`), while the other 28 returned authentication failures. Per Minh's current operating rule, failed API profiles are treated as unusable/banned for this work. Of the five responding profiles, the existing T4 probe ledger marks the first four CPU-only. The fresh standard-T4-only `pool-gpu-probe` for `vkhoinguyen` completed on 2026-12-19 with `gpu=yes (Tesla T4)`; its output reports CUDA available, `Tesla T4`, and two devices. The quota query after the follow-up probe showed 29.99 GPU hours remaining, and the two recent kernels checked were `COMPLETE`. This is an account diagnostic, not a BioMetrics run. Do not use `vkhoinguyen` to run the same M2 job while the originally assigned `minh2duy` account restriction is unresolved.

A separate tiny standard-T4 kernel, `vkhoinguyen/bm-minh-t4-device-check`, was pushed to capture `nvidia-smi -L` directly. It is still `QUEUED` and has no log yet; poll this exact slug and retrieve its output if it completes. Do not push a duplicate.

After Kaggle API access is restored, from the repository root run:

```bash
STAGE="${TMPDIR:-/tmp}/minh-stage-smoke"
python3 seminar2/lanes/minh/build_kernel.py \
  --slug bm-minh-smoke-v2 --owner minh2duy \
  --run fsl_official:2022 --run erm:2022 --steps 200 \
  --extra "--log-every 20 --val-every 200 --crossdata-limit 20" \
  --stage-root "$STAGE"
python3 ~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py run minh2duy -- \
  kernels push -p "$STAGE/bm-minh-smoke-v2"
```

When complete, retrieve the output with `kaggle_pool.py output minh2duy/bm-minh-smoke-v2 seminar2/lanes/minh/smoke` and confirm both model directories contain 200-step logs, valid `results.json`, `box_key_count=103797`, and GPU evidence in `progress.log`. Send Hòa the measured seconds per step and total wall time for both models. M3 stays unlaunched until Hòa explicitly approves it.

## M3 and M4

Update 2026-12-19: `launch_m3.sh --account USER --minh-approved` records Minh's explicit instruction to proceed without waiting for Hòa; it still requires a valid M2 smoke and authorized access to all inputs. `aggregate_m4.sh USER` retrieves all three seed kernels from the same owner specified for the sequential M3 launch. The earlier retrieval script incorrectly assumed three different owners. Do not launch before resolving the source dataset's HTTP 403 and verifying all mounts.

`PREREG.md` fixes six runs: official FSL and ERM at seeds 2022–2024, 4,000 steps each. The launcher runs one seed kernel at a time with a 3.5-hour watchdog. It requires an authorization flag and validates both 200-step M2 outputs, the box count, final step, CUDA device, training logs, and T4 evidence in `progress.log`. Staging is unique, and each generated kernel specifies Tesla T4 with an empty `competition_sources` list. `aggregate_m4.py` requires all six outputs, validates the registered protocol and paired sample keys/labels, recalculates AUC from per-item predictions, and reports both cross-domain endpoints as primary. No M3 output exists yet.

## After E1 (2026-12-20 to 2026-12-22)

Every run below was pre-registered before launch; the PREREG file names the gates. All kernels are owned by `vkhoinguyen` (the only account with a GPU and internet that authenticates from the Mac). Build a kernel with `build_kernel.py` from the main checkout (the gitignored NUAA id lives there), push with `kaggle_pool.py run vkhoinguyen -- kernels push -p <dir>`, and never re-push a slug that `kaggle_pool.py status` already knows.

| Run | PREREG | Kernel | Output | Aggregation |
|---|---|---|---|---|
| K3, one part off at a time (15 runs) | `seminar2/lanes/kiet/ablation/PREREG.md` | `bm-k3-ablation` | `k3/runs/` | `aggregate_k3.py --control fsl_official` → `k3/summary.json`; `hter_table.py` → `k3/hter.json` |
| H2 and Q3 audit (CPU work on GPU kernel) | `TASKS.md` H2, Q3 | `bm-h2q3-audit` | `h2q3_audit/` | inside the kernel (`audit_h2q3.py`) |
| H3, SIM per image (6 runs) | `H3_PREREG.md` | `bm-h3-simps` | `h3/` | `aggregate_h3.py`, `hter_table.py --tag-from-sim`, `h3_slices.py`, `replicate_gap.py` |
| E2, FSL Base (6 runs) | `E2_PREREG.md` | `bm-e2-base` | `e2/runs/` | `zsh pull_and_aggregate.sh e2` |
| E3, lightweight FSL (6 runs) | `E3_PREREG.md` | `bm-e3-lite` | `e3/runs/` | `zsh pull_and_aggregate.sh e3` |
| C1, compression probe (CPU, inference only) | `C1_PREREG.md` | `bm-c1-compression` (`build_kernel.py --probe --audit-ckpt vkhoinguyen/bm-e1-ckpt-all --no-nuaa`) | `c1/` | `zsh pull_and_aggregate.sh c1` (runs `c1_verdict.py`) |
| Post-enrolment calibration (CPU, 12 NUAA checkpoints) | `seminar2/results/posthoc_20261217/PREREG.md` + `posthoc/PREREG_NOTE.md` | `bm-ph-minh-fsl`, `bm-ph-minh-erm` (`seminar2/posthoc/kaggle/build.py --posthoc`) | `posthoc/out/` | `seminar2/posthoc/analyze.py`, after the plain-arm reproduction check |

Figures for the final report: `python3 seminar2/lanes/minh/plot_synth_curves.py` (ROC and DET from E1 and H3 predictions).
