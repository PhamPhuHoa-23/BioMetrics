# Mã đã chạy giao thức OCIM

`patches/` là các thay đổi so với mã gốc `docs/UniDefense`:
- `fsl_single_gpu.patch`: chạy trên một GPU, đọc LMDB với thư viện mới, gọi đúng hàm huấn luyện của FSL.
- `no_dfm.patch`: tắt DFM.
- `resnet18.patch`: tắt DFM, SIM, mất mát bộ ba và mất mát tái tạo, chỉ còn ResNet-18 với cross-entropy.

Dựng mã rồi huấn luyện (cần GPU và file ảnh mặt đã cắt `ext.npz`, `ext2.npz`; hai file này không nằm trong kho):

```bash
bash seminar2/ocim/build_code.sh tmp/ocim_code
# chép trọng số ResNet-18 ImageNet vào ckpt/ của từng bản
for v in V0 V3 V22; do mkdir -p tmp/ocim_code/UD_$v/ckpt; cp resnet18-5c106cde.pth tmp/ocim_code/UD_$v/ckpt/; done
export PYTHONPATH=seminar2/local:seminar2/demo:seminar2/lanes/hoa
python seminar2/lanes/hoa/multi_source.py --work tmp/ocim --faces ext.npz,ext2.npz --code tmp/ocim_code \
  --siw none --no-siw --val-frac 0.15 --steps 2000 --seeds 2022 2023 2025 --arms V0 V3 V22 --score-dir scores --bn-dir scores_bn
```

V0 là FSL, V3 là FSL tắt DFM, V22 là ResNet-18. Các phương pháp so sánh chạy theo `seminar2/baselines/README.md`. Kết quả: `seminar2/results/ocim_20261230/RESULTS.md`.
