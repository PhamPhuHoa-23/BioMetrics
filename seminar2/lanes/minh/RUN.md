# Lane Minh: run record

## M1

Completed against `docs/UniDefense` commit `6213c4e`; see `code_mapping_check.md` for all eight rows and exact source lines.

## M2

The first smoke kernel, `minh2duy/bm-minh-smoke`, was queued on 2026-12-18. It was built before the attached Kaggle dataset's filename conversion was checked, and its code only searches for `.json.gz`; the mounted file is `.json`. Treat it as an invalid smoke attempt and do not use it to estimate runtime.

The builder now searches for either suffix and checks the SHA-256 of the decompressed file against the registered local box data before training. The Kaggle-mounted file was downloaded and its decompressed SHA-256 matched the registered source exactly. A rebuilt kernel compiles locally as a single Python source, but could not be pushed or polled on 2026-12-19 because the account-scoped Kaggle CLI returned `Authentication required`.

On 2026-12-19, Kaggle's sign-in page reported the selected account as suspended or banned. Minh's existing guidance is to prioritize the appeal and not create new accounts or send multiple tickets. The OAuth attempt was stopped; no alternate profile was authenticated and no M2 rerun or M3 launch was made. Resume Kaggle work after the appeal path is clear; M3 additionally requires Hòa's explicit approval.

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

M3 launch and output retrieval are scripted in `launch_m3.sh` and `aggregate_m4.sh`. `PREREG.md` fixes six runs: official FSL and ERM at seeds 2022–2024, 4,000 steps each. The M4 aggregator requires all six outputs, checks the registered protocol, checks matching sample keys and labels, recalculates AUC from per-item predictions, and reports both cross-domain endpoints as primary. No M3 output exists yet.
