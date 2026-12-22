#!/bin/bash
# Tải đúng phiên bản code của các phương pháp mà nhóm đã kiểm (không có dữ liệu, không có trọng số). Chạy: bash clone_baselines.sh [thư mục đích]
D=${1:-baselines}; mkdir -p "$D"; cd "$D"
get() { # tên repo commit
  [ -d "$1" ] || git clone -q "$2" "$1"; git -C "$1" checkout -q "$3" && echo "OK $1 @ ${3:0:7}"; }
get SSDG-CVPR2020   https://github.com/taylover-pei/SSDG-CVPR2020      c268920a7408ca78fb425954de2bf5745d1c660a
get MADDoG          https://github.com/rshaojimmy/MADDoG               df11fc7d25252c1205d7ab4b057a0fc0ba697e51
get AAAI2020-RFMetaFAS       https://github.com/rshaojimmy/AAAI2020-RFMetaFAS   7bf0809423541643079bfd658bce569bf5c671b6
get SSAN            https://github.com/wangzhuo2019/SSAN               f4c2cbcd351a57766fc2ee7b83bde620c5cb00fc
get SAFAS           https://github.com/sunyiyou/SAFAS                  72436d496d40c826dc1dc3b5e3c3bb2d6e1deb44
get CDCN            https://github.com/ZitongYu/CDCN                   fd8370e8f32bdd090a3552f5a1fe4c301fa99f2b
get LMFD-PAD        https://github.com/meilfang/LMFD-PAD               47d699ad7e3ba1b199e8bbaa1e60cb64930d8ea8
get CF-PAD          https://github.com/meilfang/CF-PAD                 4036580cad5057068c9cbb3e85d5c791115bf1ce
get simsiam         https://github.com/facebookresearch/simsiam        a7bc1772896d0dad0806c51f0bb6f3b16d290468
get fas-patchnet    https://github.com/filonenkoa/fas-patchnet         6183db39164072659c813839e25f15aae2f21701   # bản cài lại của cộng đồng, KHÔNG phải của tác giả PatchNet
# ANRL: mã chính thức nằm trong kho TFace của Tencent (phần chống giả mạo); repo ANRL_for_FAS chỉ có README
[ -d TFace ] || git clone -q --depth 1 --filter=blob:none --sparse https://github.com/Tencent/TFace TFace
git -C TFace sparse-checkout set security/tasks/Face-Anti-Spoofing security/common
git -C TFace fetch -q --depth 1 origin 171ec1434aca0972e111663ac646c9c1e3e44b5b 2>/dev/null; git -C TFace checkout -q 171ec1434aca0972e111663ac646c9c1e3e44b5b && echo "OK TFace @ 171ec14"

# bản đồ độ sâu: khớp mô hình mặt 3D (thay PRNet); cần để chạy make_depth.py
get 3DDFA_V2        https://github.com/cleardusk/3DDFA_V2              1b6c67601abffc1e9f248b291708aef0e43b55ae
