#!/bin/zsh
# Pull one finished lane-Minh kernel and run its pre-registered aggregation.
#   zsh seminar2/lanes/minh/pull_and_aggregate.sh e2|e3|c1
set -e
cd "$(dirname "$0")/../../.."
P=~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py
L=seminar2/lanes/minh
case "$1" in
  e2) slug=bm-e2-base; dir=$L/e2; ctrl=fsl_base ;;
  e3) slug=bm-e3-lite; dir=$L/e3; ctrl=fsl_official ;;
  c1) slug=bm-c1-compression; dir=$L/c1 ;;
  *) echo "usage: $0 e2|e3|c1"; exit 2 ;;
esac
python3 $P status vkhoinguyen/$slug | grep -q COMPLETE || { echo "$slug not COMPLETE"; exit 1; }
mkdir -p $dir/runs
if [ "$1" = c1 ]; then
  python3 $P output vkhoinguyen/$slug $dir/raw >/dev/null
  cp $dir/raw/c1/c1_probe.json $dir/raw/status.json $dir/
  python3 $L/c1_verdict.py | tee $dir/TABLE.md
  exit 0
fi
python3 $P output vkhoinguyen/$slug $dir/runs >/dev/null
cp $L/e1/.gitignore $dir/runs/.gitignore
python3 - "$dir/runs/status.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
bad = [r for r in s["results"] if r["rc"] != 0 or r["last_step"] != 4000]
print("runs", len(s["results"]), "bad", bad, "done", s.get("done"))
sys.exit(1 if bad or len(s["results"]) != 6 else 0)
PY
python3 seminar2/lanes/kiet/ablation/aggregate_k3.py $dir/runs/fsl_*_s20* --checkpoint final --control $ctrl \
  --json-out $dir/summary.json --md-out $dir/TABLE.md
python3 $L/hter_table.py $dir/runs/fsl_*_s20* --json-out $dir/hter.json
find $dir/runs -name '*.pt' -delete
