#!/usr/bin/env bash
# M4: pull the three sequential seed kernels from the account used for M3.
# Usage: bash seminar2/lanes/minh/aggregate_m4.sh [ACCOUNT]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
POOL=~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py
ACCOUNT="${1:-minh2duy}"
[[ "$ACCOUNT" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid account' >&2; exit 2; }
E=seminar2/lanes/minh/e1; mkdir -p "$E"
for seed in 2022 2023 2024; do
  python3 "$POOL" output "$ACCOUNT/bm-minh-e1-s$seed" "$E/s$seed"
done
python3 seminar2/lanes/minh/aggregate_m4.py --root "$E" --json-out "$E/summary.json" --md-out seminar2/lanes/minh/RESULT.md
