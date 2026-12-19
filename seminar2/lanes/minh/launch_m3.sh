#!/usr/bin/env bash
# M3: E1, fsl_official + erm x seeds 2022-2024 = 6 runs in 3 kernels (one seed per kernel, one model per T4).
# DO NOT RUN before Hoa replies "chay". One job per account: 3 accounts, one kernel each.
# Usage: bash seminar2/lanes/minh/launch_m3.sh [--dry]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
POOL=~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py
STAGE="${TMPDIR:-/tmp}/minh-stage-m3"; rm -rf "$STAGE"; mkdir -p "$STAGE"
if [ "${1:-}" != "--dry" ]; then
  python3 seminar2/lanes/minh/upload_boxes.py minh2duy daosyduyminh osduyminh
fi
i=0
for acct in minh2duy daosyduyminh osduyminh; do
  seed=$((2022 + i)); i=$((i + 1))
  slug="bm-minh-e1-s${seed}"
  python3 seminar2/lanes/minh/build_kernel.py --slug "$slug" --owner "$acct" --run fsl_official:$seed --run erm:$seed \
    --steps 4000 --deadline-h 11 --stage-root "$STAGE"
  if [ "${1:-}" != "--dry" ]; then python3 "$POOL" run "$acct" -- kernels push -p "$STAGE/$slug"; fi
done
