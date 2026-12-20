#!/usr/bin/env bash
# M3: E1, fsl_official + erm x seeds 2022-2024 = 6 runs in 3 sequential kernels.
# Requires verified data access, an actual T4 smoke, and explicit authorization.
# Usage: bash seminar2/lanes/minh/launch_m3.sh [--dry] [--minh-approved] [--account USER]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
POOL=~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py
ACCOUNT=minh2duy
DRY=0
APPROVED=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry) DRY=1; shift ;;
    --hoa-approved|--minh-approved) APPROVED=1; shift ;;
    --account) [ "$#" -ge 2 ] || { echo 'Missing account' >&2; exit 2; }; ACCOUNT="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ "$ACCOUNT" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Invalid account' >&2; exit 2; }
if [ "$DRY" -eq 0 ] && [ "$APPROVED" -ne 1 ]; then
  echo 'Refusing M3 launch: explicit authorization flag is required.' >&2
  exit 2
fi
if [ "$DRY" -eq 0 ]; then
  python3 - <<'PY'
import json
from pathlib import Path

root = Path("seminar2/lanes/minh/smoke")
log = root / "progress.log"
if not log.is_file() or "nvidia-smi -L:" not in log.read_text(encoding="utf-8") or "Tesla T4" not in log.read_text(encoding="utf-8"):
    raise SystemExit("Refusing M3 launch: M2 progress.log must confirm nvidia-smi Tesla T4.")
for model in ("fsl_official", "erm"):
    d = root / f"{model}_s2022"
    res_path = d / "results.json"
    pred_path = d / "predictions.json.gz"
    train_path = d / "train.log"
    if not all(p.is_file() for p in (res_path, pred_path, train_path)):
        raise SystemExit(f"Refusing M3 launch: incomplete M2 smoke outputs for {model}.")
    r = json.loads(res_path.read_text(encoding="utf-8"))
    train_log = train_path.read_text(encoding="utf-8", errors="replace")
    if (r.get("model") != model or r.get("base_model") != model or r.get("seed") != 2022 or
            r.get("steps") != 200 or r.get("split_seed") != 2022 or r.get("device", "").split(":", 1)[0] != "cuda" or
            (r.get("fta") or {}).get("box_key_count") != 103797 or
            (r.get("checkpoints", {}).get("final") or {}).get("step") != 200 or
            f"step 200/200" not in train_log):
        raise SystemExit(f"Refusing M3 launch: M2 smoke protocol/evidence failed for {model}.")
PY
fi
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/minh-stage-m3.XXXXXX")"
echo "Staging M3 kernels under $STAGE"
if [ "$DRY" -eq 0 ]; then
  python3 seminar2/lanes/minh/upload_boxes.py "$ACCOUNT"
fi
for seed in 2022 2023 2024; do
  slug="bm-minh-e1-s${seed}"
  python3 seminar2/lanes/minh/build_kernel.py --slug "$slug" --owner "$ACCOUNT" --run fsl_official:$seed --run erm:$seed \
    --steps 4000 --deadline-h 3.5 --stage-root "$STAGE" --synth-src "${SYNTH_SRC:-$ACCOUNT/bm-synthaspoof-fetch}"
  if [ "$DRY" -eq 0 ]; then
    python3 "$POOL" run "$ACCOUNT" -- kernels push -p "$STAGE/$slug"
    queued_since=-1
    while true; do
      status="$(python3 "$POOL" status "$ACCOUNT/$slug")"
      case "$status" in
        *COMPLETE*) break ;;
        *ERROR*|*CANCEL*) echo "$status" >&2; exit 1 ;;
        *QUEUED*)
          [ "$queued_since" -ge 0 ] || queued_since=$SECONDS
          if [ $((SECONDS - queued_since)) -ge 5400 ]; then
            echo "$status (queued for 90 minutes; stopping before the next seed, do not duplicate)" >&2
            exit 1
          fi
          ;;
        *RUNNING*) queued_since=-1 ;;
        *) echo "Unrecognized Kaggle status: $status" >&2; exit 1 ;;
      esac
      sleep 60
    done
  fi
done
