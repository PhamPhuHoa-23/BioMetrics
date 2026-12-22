#!/bin/bash
# Chạy MỘT phương pháp cho cả 4 miền đích và các seed. Ví dụ:
#   bash seminar2/baselines/run_method.sh ssdg  /kaggle/input/bio-ext-faces-private/ext.npz,/kaggle/input/bio-ext2-faces-private/ext2.npz  resnet18-5c106cde.pth  "2022 2023"
# Ghi điểm vào ./scores/<TEN>_<đích>_s<seed>.npz. Lượt nào đã có file thì bỏ qua (chạy lại được sau khi bị ngắt).
M=$1; FACES=$2; W=$3; SEEDS=${4:-"2022 2023"}; EXTRA=${5:-}
cd "$(dirname "$0")"
for s in $SEEDS; do for t in msu casia oulu nuaa; do
  python methods/$M/run.py --faces "$FACES" --target $t --seed $s --weights "$W" --out-dir scores $EXTRA || echo "FAILED $M $t $s"
done; done
python ../handoff_baselines/check_scores.py scores --faces "$FACES" || true
