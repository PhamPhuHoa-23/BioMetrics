# Kiểm số liệu báo cáo Seminar 2 (việc K3)

Phạm vi: mọi con số trong `seminar2/report/main.tex` (bản ngày 17/12/2026). Mỗi dòng ghi số, vị trí trong `main.tex`,
file nguồn và dòng nguồn, kết luận. Bảng đối chiếu mã với công thức (Bảng 2.1, `main.tex` dòng 218-244) chỉ được kiểm
phần con số; tên file, hàm và mô tả do việc M1 kiểm. `refs.tex` không thuộc phạm vi (việc Q2).

Ký hiệu nguồn: `PAPER` = `docs/Cao_..._WACV_2025_paper.pdf` (trang theo số trang in, PDF trang 1 = tr. 1005);
`UD` = `docs/UniDefense` commit `6213c4e`; `R/` = `seminar2/results/`.

Kết luận chung: không số nào sai giá trị so với nguồn. 1 chỗ đã sửa câu chữ để số không gây hiểu nhầm (số 2 bước
huấn luyện, mục 7). 4 số chưa có file nguồn trong kho (mục 8); cập nhật 17/12: 2 số đã có nguồn (K1 log, đo chi phí), còn 2 (số người OCIM, 16 GB VRAM).

## 1. Số của bài báo

| Số trong báo cáo | Dòng main.tex | Nguồn | Kết luận |
|---|---|---|---|
| 4% đến 26% số tần số | 128 | PAPER Hình 3, tr. 1008 (R của SSDG, SSAN, SA-FAS: 4% đến 26%) | Khớp. Lưu ý lời văn tr. 1008 của bài viết "5%-15%"; báo cáo dùng số trên hình |
| ảnh mảnh 16x16 | 128 | `UD/config_template/ocim/model_fsl.yml` dòng 7 (`patch_size: 16`) | Khớp |
| HTER 7,40%, AUC 97,86% | 128, 133 | PAPER Bảng 1, tr. 1011 (hàng Ours, cột Avg.) | Khớp |
| 14,95% HTER / 93,36% AUC | 133 | PAPER Bảng 4, tr. 1012 (hàng Baseline, Avg.) | Khớp |

## 2. Dữ liệu và giao thức

| Số trong báo cáo | Dòng main.tex | Nguồn | Kết luận |
|---|---|---|---|
| 70/15/15 | 133, 142, 156, 165 | `seminar2/train_synthaspoof.py` dòng 1013-1014 (`train-ratio 0.70`, `dev-ratio 0.15`); `seminar2/data/synthaspoof.py` dòng 183 | Khớp |
| `split_seed=2022` | 156, 181 | `seminar2/train_synthaspoof.py` dòng 1012 | Khớp |
| 103.797 ảnh; 25.000 ID | 156, 183, 377 | `seminar2/README.md` dòng 17; `README.md` dòng 73 | Khớp |
| Print 3.800, Webcam 25.000, Samsung 24.999, iPad 24.998 | 156 | `seminar2/README.md` dòng 17 | Khớp (tổng 78.797 giả + 25.000 thật = 103.797) |
| MTCNN phóng 1,3 lần | 154, 156, 179, 183 | `R/crossdata_allseeds_20261113/RESULTS.md` dòng 7; `README.md` dòng 73 | Khớp |
| NUAA 12.614 ảnh, 15 người | 158 | `seminar2/data/PUBLIC_ALTERNATIVES.md` dòng 9 (15 người; 5.105 thật + 7.509 giả); `R/nuaa_20261111/RESULTS.md` (train 1.743 + 1.748, test 3.362 + 5.761) | Khớp (hai nguồn cộng ra cùng 12.614) |
| Unidata/Axon 137 mẫu, 75 thật, 62 giả, 9/9/24/20 | 160 | `R/crossdata_allseeds_20261113/RESULTS.md` dòng 17-21; `R/crossdata_20261112/RESULTS.md` dòng 14-19 | Khớp |
| khoảng 40 người thật | 160 | `seminar2/data/PUBLIC_ALTERNATIVES.md` dòng 20-21 (9 người + khoảng 30 người) | Khớp ở mức ước lượng |
| CC BY-NC / CC BY-NC-ND 4.0 | 160 | `seminar2/data/PUBLIC_ALTERNATIVES.md` dòng 20-24 | Khớp |
| ngưỡng MTCNN 0,9 | 174 | `README.md` dòng 73 (`min_prob=0.9`); `R/webui_check_20261112_mtcnn/RESULTS.md` dòng 4 | Khớp |
| TAR@FAR 5% và 1% | 174 | `README.md` dòng 116 | Khớp |
| ngày 16/12/2026, 22/12/2026 | 143, 154, 312 | `STATE.md` mục "Now" | Khớp |

## 3. Cấu hình, môi trường, thay đổi so với bài báo

| Số trong báo cáo | Dòng main.tex | Nguồn | Kết luận |
|---|---|---|---|
| AdamW lr 1e-4, weight decay 5e-5, amsgrad | 179, 239 | `UD/config_template/ocim/model_fsl.yml` dòng 18-22; `seminar2/baseline/erm_resnet18.py` dòng 67-68; `seminar2/train_synthaspoof.py` dòng 1024-1025 | Khớp |
| Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Tesla T4 | 181 | `R/smoke_20261111/smoke_report.json` (stages.hardware, stages.versions) | Khớp. Lưu ý: máy smoke có 2 GPU T4; "16 GB VRAM" là thông số của T4, không có trong file |
| timm 0.9.16, albumentations 1.4.2, lmdb 1.4.1 | 181 | `requirements.txt` dòng 7, 8, 13 | Khớp |
| seed 2022..2024; NUAA 2022..2029 | 181 | `README.md` mục 5; `R/nuaa_seeds_20261113/RESULTS.md` dòng 11 | Khớp |
| 4.000 bước x 40 ảnh | 183 | `seminar2/train_synthaspoof.py` dòng 1019, 1021 | Khớp |
| 8.000 bước x 60 ảnh, 3 miền | 183, 227, 239 | `UD/config_template/ocim/data_m.yml` (`num_steps: 8000`, 3 miền huấn luyện); `model_fsl.yml` (`train_batch_size: 10`, 3 miền x 2 lớp x 10 = 60) | Khớp |
| 4 bản vá | 137, 183, 251 | `README.md` mục 3 (liệt kê 4 bản vá của `apply_compat.py`) | Khớp |

## 4. Kiểm chứng khớp logit (đoạn mới thêm ngày 17/12)

| Số trong báo cáo | Dòng main.tex | Nguồn | Kết luận |
|---|---|---|---|
| lô 2x3x256x256 | 137 | `seminar2/models/test_fsl_core.py` dòng 137 | Khớp |
| sai khác < 1e-5 | 137, 377 | `seminar2/models/test_fsl_core.py` dòng 141-142 | Khớp |
| `mid_depth=256` truyền vào `bias` | 137, 261 | `UD/model/fsl.py` dòng 94 và dòng 47 (`ResBlock2.__init__(self, bias, ...)`); `model_fsl.yml` dòng 4 | Khớp |
| 26 bài đạt, 1 bỏ qua | 137 | Lần chạy lại ngày 17/12/2026 do điều phối viên báo; chưa có log trong kho | Chưa có file nguồn. Việc K1 sẽ lưu `R/tests_*/pytest.log`; khi có log cần đối chiếu lại số này |

## 5. Chi tiết mã gốc (Mục 2.2) và số trong Bảng 2.1

| Số trong báo cáo | Dòng main.tex | Nguồn | Kết luận |
|---|---|---|---|
| dòng 267 gọi `train_unidefense_model` | 253 | `UD/engine/ocim_engine.py` dòng 267 | Khớp |
| `train_fsl_model` ở dòng 383 | 253 | `UD/engine/abstract_engine.py` dòng 383 | Khớp |
| `.next()` ở dòng 241 | 254 | `UD/engine/ocim_engine.py` dòng 241 | Khớp |
| `forward` dòng 284-325 (bộ tự mã hóa) | 231 | `UD/model/fsl.py` dòng 284 (`dec_feat1`) đến 325 (`loss_dict["freq"]`) | Khớp |
| dòng 327-335 (DFM) | 235, 259 | `UD/model/fsl.py` dòng 327 (`np.random.rand() > 0.5`) đến 335 | Khớp |
| K=4 ở phụ lục, `mc_steps=3` | 235, 259 | phụ lục bài báo; `UD/config_template/ocim/model_fsl.yml` dòng 8 | Khớp |
| 8 mặt nạ, l1 = 1..8 | 235, 259 | `UD/model/fsl.py` dòng 100-101 (`generate_disc(16, i)`); `UD/model/modules.py` dòng 29-35 | Khớp |
| 142/256 ô (55,5%), 113 ô l1 >= 9, tâm (8,8) | 259, 277 | Tính lại từ `generate_disc`: vòng l1 = 1..7 có 4k ô (112), vòng 8 bị cắt còn 30 ô; 112 + 30 = 142; 256 - 142 - 1 = 113; `analysis/README.md` mục cuối | Khớp |
| 113/255 = 44,3% | 277 | Tính lại: 113 / 255 = 0,4431 | Khớp |
| xác suất DFM 0,5 | 235, 259 | `UD/model/fsl.py` dòng 327 | Khớp |
| alpha(t) = (1 - cos(pi t / 500))/2 + 1e-3, 500 bước | 260 | `UD/model/fsl.py` dòng 263-264 | Khớp |
| lô 96 ảnh khi kiểm thử | 260 | `UD/config_template/ocim/model_fsl.yml` (`test_batch_size: 96`) | Khớp |
| 512 kênh thực + ảo của SIM | 237, 260 | `UD/model/fsl.py` dòng 146-160 (`theta`, `phi` chiếu 128 lên 256 kênh, `RFFT2` ghép phần thực và ảo: 2 x 256) | Khớp |
| RandomResizedCrop scale [0.2, 1.0], HorizontalFlip 0.5 | 227 | `UD/config_template/ocim/data_m.yml` | Khớp |
| `test_fpv=10` | 241 | `UD/config_template/ocim/data_m.yml` (`test_fpv: 10`) | Khớp |
| lambda: 0,1 (bộ ba), 1,0 (tần số) | 239 | `UD/config_template/ocim/model_fsl.yml` dòng 15-16 | Khớp |
| 6,42 xuống 5,35 GFLOPs (-16,7%) | 261, 281, 316 | `analysis/README.md` dòng 24-25; tính lại (6,42 - 5,35)/6,42 = 16,7% | Khớp |
| lãng phí 1,07 GFLOPs | 276 | `analysis/README.md` dòng 21 | Khớp |
| 12,02 triệu tham số | 276, 281 | `analysis/README.md` dòng 24 | Khớp |
| `ResBlock2` 4,7M; khối phổ 0,57M | 276, 281 | `R/siw_cross_spoof_pilot_20261118/RESULTS.md` dòng 58-59 | Khớp |

## 6. Kết quả và kế hoạch

| Số trong báo cáo | Dòng main.tex | Nguồn | Kết luận |
|---|---|---|---|
| AUC gộp FSL 0,475, ResNet-18 0,521, 6 seed, FSL hơn 0/6 | 278 | `R/crossdata_allseeds_20261113/RESULTS.md` dòng 21 | Khớp |
| ảnh in A4 0,879 | 278 | cùng file, dòng 17 | Khớp |
| ma-nơ-canh 0,095, lọt 100% ở ngưỡng 0,5 | 278 | cùng file, dòng 20 và dòng "Theo vật liệu" (ma-nơ-canh 100%) | Khớp |
| 7,87M tham số, 4,81 GFLOPs (bản cải tiến) | 281 | `seminar2/models/fsl_core.py` dòng 466 (chú thích); `README.md` mục 2 | Đã đo 17/12: 7,867M tham số, 4,813 GFLOPs (`analysis/results/model_cost_20261217.json`, sinh bởi `analysis/model_cost.py`). Khớp |
| giảm 4,1M tham số | 316 | 4,7 - 0,57 = 4,13 (khối `ResBlock2`); 12,02 - 7,87 = 4,15 (cả mô hình) | Khớp với cả hai cách tính khi làm tròn xuống một chữ số; không đổi |
| 13 lượt = 7 + 3 + 3 | 286-290 | Tính lại: E1 3 + 3 + 1 = 7, E2 3, E3 3 | Khớp |

## 7. Khai báo AI (Phụ lục)

| Số trong báo cáo | Dòng main.tex | Nguồn | Kết luận |
|---|---|---|---|
| giải mã mẫu 200 ảnh | 377 | `STATE.md` mục "Now" (smoke CPU 200/200 ảnh) | Khớp |
| chạy thử 2 bước huấn luyện | 377 | `seminar2/test_train_synthaspoof.py` dòng 46-47 (`--steps 2`) chạy trên tệp ZIP giả lập, không phải dữ liệu thật | **Đã sửa câu chữ**: ghi rõ "trên tệp ZIP giả lập của kiểm thử đơn vị" |

## 8. Số chưa có file nguồn trong kho

| Số | Dòng main.tex | Việc cần làm |
|---|---|---|
| Số người của OCIM (O 55, C 50, I 50, M 35) | 154 | Đúng với bài công bố của từng bộ dữ liệu theo hiểu biết chung, nhưng kho chưa có file nguồn và `refs.tex` chưa có bài gốc của OULU-NPU, CASIA-FASD, Replay-Attack, MSU-MFSD. Đề nghị Q2 thêm trích dẫn hoặc bỏ số |
| 26 bài đạt, 1 bỏ qua | 137 | Xong: câu trong main.tex đã đổi thành 51/51, 0 bỏ qua, nhưng còn dẫn đường cũ `seminar2/results/tests_20261217/pytest.log` (commit d2a84e0); tệp nay ở `seminar2/lanes/kiet/tests/pytest.log`, Hòa sửa đường dẫn trong main.tex |
| 7,87M, 4,81 GFLOPs | 281 | Xong: `analysis/results/model_cost_20261217.json` |
| 16 GB VRAM | 181 | Thông số phần cứng của T4, không nằm trong `smoke_report.json`; giữ hoặc bỏ tùy nhóm |
