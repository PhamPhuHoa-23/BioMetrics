#!/usr/bin/env bash
# Dựng ba bản mã FSL đã dùng cho giao thức OCIM từ submodule docs/UniDefense.
#   bash seminar2/ocim/build_code.sh <thư mục ra>
# UD_V0: FSL; UD_V3: FSL tắt DFM; UD_V22: ResNet-18 (tắt các phần tần số).
set -e
OUT=${1:?thiếu thư mục ra}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
P="$ROOT/seminar2/ocim/patches"
for v in V0 V3 V22; do
  d="$OUT/UD_$v"
  [ -e "$d" ] && { echo "$d đã có, bỏ qua"; continue; }
  mkdir -p "$d"
  git -C "$ROOT/docs/UniDefense" -c core.autocrlf=false archive HEAD | tar -x -C "$d"
  git -C "$d" init -q
  ap() { git -C "$d" -c core.autocrlf=false apply "$P/$1"; }
  ap fsl_single_gpu.patch
  if [ $v = V3 ]; then ap no_dfm.patch; fi
  if [ $v = V22 ]; then ap resnet18.patch; fi
  rm -rf "$d/.git"   # kho git tạm vừa tạo ở trên
  echo "xong $d"
done
