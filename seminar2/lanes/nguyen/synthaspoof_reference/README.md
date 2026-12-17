# Tư liệu đối chứng thăm dò trên `SynthASpoof` (`24` lượt x `4.000` bước)

> **Phạm vi và ranh giới lane:** Thư mục này nằm trong `seminar2/lanes/nguyen/` với vai trò **tư liệu thăm dò đối chứng** chạy độc lập trước thời điểm chốt phân tách lane (`seminar2/TASKS.md`, 17/12/2026). **Không thay thế** phần tái lập `M3` của Minh và cắt bỏ `K3` của Kiệt trên mã gốc `docs/UniDefense`.
> - `3` lượt `erm` (`s2022..2024`) dùng `torchvision.models.resnet18` chuẩn (cùng kiến trúc baseline của `M3`, có thể đối chiếu chéo).
> - `21` lượt còn lại chạy trên bản tự cài đặt `fsl_core.py` (chưa phải mã gốc `docs/UniDefense` do 3 lượt `fsl_official` gặp lỗi `torch.load` `weights_only=True` trên PyTorch >= 2.6 khi nạp tệp `resnet18-5c106cde.pth` định dạng `.tar` cũ).

Nguồn số liệu đầy đủ từng lượt: `summary_24runs.json`.

---

## 1. Thiết lập đã chạy (`24/24` lượt hoàn tất)

- **Dữ liệu huấn luyện:** `SynthASpoof` (`103.797` ảnh, `25.000` danh tính tổng hợp, chia 70/15/15 tách danh tính với `split_seed=2022`, `0` trùng ID), cắt mặt bằng bộ hộp MTCNN `1,3x` đủ `103.797` khóa (`103.748` dò thấy mặt, `49` FTA = `0,0472%`).
- **Huấn luyện:** `4.000` bước, `batch_size=40` (cân bằng 50/50 thật/giả, chia đều 4 nhánh tấn công), 3 seed (`2022, 2023, 2024`), ngưỡng chọn trên `dev` (`4.000` ảnh phân tầng).
- **Đánh giá:** tập `SynthASpoof test` độc lập (`15.562` ảnh) và chéo miền `Unidata/Axon` (`137` mẫu mặt người thật, 4 loại tấn công).

---

## 2. Bảng tổng hợp `8` cấu hình x `3` seed (`mean +/- SD`)

*(Mọi ô chéo miền `Unidata/Axon` yếu hơn mức ngẫu nhiên được liệt kê trước theo nguyên tắc báo cáo trung thực.)*

| Cấu hình (`3` seed) | `Unidata` `final@dev` AUC | `Unidata` `final@dev` HTER / BPCER / wAPCER | `Unidata` `final@0,5` HTER | `Unidata` `best_dev` AUC | `SynthTest` `final` AUC / HTER | `SynthTest` `best_dev` HTER |
|---|---:|---:|---:|---:|---:|---:|
| `erm` (ResNet-18) | `0,3853 +/- 0,0376` | `56,7%` / `59,6%` / `92,6%` | `55,0%` | `0,4101` | `1,00000` / `0,08%` | `0,07%` |
| `fsl_no_sim` (tắt SIM) | `0,3964 +/- 0,0375` | `56,6%` / `60,0%` / `100,0%` | `54,1%` | `0,4085` | `0,99999` / `0,09%` | `0,09%` |
| `fsl_v1_rim` (DFM phủ 12 vòng) | `0,3986 +/- 0,0579` | `57,6%` / `56,0%` / `100,0%` | `55,9%` | `0,4010` | `0,99996` / `0,20%` | `0,13%` |
| `fsl_core` (tự cài đặt đủ 3 mảnh) | `0,4075 +/- 0,0384` | `56,0%` / `53,3%` / `96,3%` | `55,3%` | `0,3922` | `0,99998` / `0,16%` | `0,07%` |
| `fsl_no_lf` (`lambda_lf=0`) | `0,4111 +/- 0,1211` | `53,8%` / `60,9%` / `85,2%` | `55,5%` | `0,3802` | `0,99997` / `0,14%` | `0,10%` |
| `fsl_ablation_base` (tắt FR/DFM/SIM) | `0,4130 +/- 0,0411` | `56,0%` / `63,6%` / `84,3%` | `54,5%` | `0,4048` | `0,99993` / `0,17%` | `0,06%` |
| `fsl_no_dfm` (tắt DFM) | `0,4178 +/- 0,0370` | `55,6%` / `48,9%` / `96,3%` | `51,3%` | `0,4242` | `0,99997` / `0,21%` | `0,08%` |
| `fsl_k4` (`mc_steps=4`) | `0,4287 +/- 0,0327` | `55,7%` / `53,3%` / `96,3%` | `53,2%` | `0,4443` | `0,99999` / `0,18%` | `0,18%` |

---

## 3. Ba nhận xét đối chứng hữu ích cho Issue #3 (Minh và Kiệt)

1. **Xác nhận bão hòa tuyệt đối trong miền `SynthASpoof`:** sau `4.000` bước, cả `8/8` cấu hình đều đạt `0,99993 - 1,00000` AUC (`HTER 0,08% - 0,21%`) trên `15.562` ảnh `test` độc lập. Điều này củng cố trực tiếp quyết định của Issue #3 rằng bảng chính phải đánh giá chéo miền.
2. **Không phân biệt được giữa các cấu hình trên `Unidata/Axon`:** toàn bộ `13/13` phép kiểm bootstrap ghép cặp 2 tầng (so với `erm` và so với `fsl_core`) đều có khoảng tin cậy 95% chứa `0` (AUC nằm trong `0,385 - 0,429`, `BPCER = 48,9% - 63,6%`).
3. **Cảnh báo yếu tố nhiễu định dạng trên `Unidata/Axon`:** ở **`24/24` lượt**, khung cắt từ video `.mp4` người thật bị chấm điểm giả cao hơn ảnh selfie `.jpg` người thật. Do đó khi Minh (`M3`) và Kiệt (`K3`) chấm chéo miền các checkpoint từ mã gốc `docs/UniDefense`, rất nên chấm song song trên **`NUAA test` (`9.123` ảnh `.jpg` đồng nhất định dạng)** bên cạnh `Unidata/Axon` để tách bạch chuyển miền thật với khác biệt định dạng/nén video.
