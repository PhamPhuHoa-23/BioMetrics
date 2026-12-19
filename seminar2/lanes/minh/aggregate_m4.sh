#!/usr/bin/env bash
# M4: pull the 3 kernel outputs into seminar2/lanes/minh/e1/ and aggregate. Run after the kernels finish.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
POOL=~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py
E=seminar2/lanes/minh/e1; mkdir -p $E
i=0
for acct in minh2duy daosyduyminh osduyminh; do
  seed=$((2022 + i)); i=$((i + 1))
  python3 "$POOL" output "$acct/bm-minh-e1-s$seed" "$E/s$seed"
done
python3 seminar2/lanes/minh/aggregate_m4.py --root "$E" --json-out "$E/summary.json" --md-out seminar2/lanes/minh/RESULT.md
