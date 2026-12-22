# Kết quả nhánh dữ liệu mở: NUAA (Kaggle T4, 2026-11-11)

> Lần 1, baseline chưa công bằng (seed FSL đổi chưa hết, ResNet-18 dùng AdamW thường). Số chính thức: `../nuaa_seeds_20261113/RESULTS.md`.

Kernel `hnhhctiliu/biometrics-s2-nuaa`, 1 × Tesla T4, 1,46 giờ. Mã gốc UniDefense commit `6213c4e` đã vá
(`seminar2/patches/apply_compat.py`). Dữ liệu: NUAA Detectedface, danh sách train/test chính thức
(train 1.743 thật + 1.748 giả; test 3.362 thật + 5.761 giả), tính chỉ số theo từng ảnh.
3.000 bước, 20 ảnh mỗi bước, đánh giá mỗi 250 bước (12 lần), 3 seed (2022, 2023, 2024). Chỉ số và ngưỡng theo mã
gốc (`cal_metrics`, ngưỡng EER chọn trên tập test). Số liệu thô: `nuaa_results.json` (danh sách `evals` của FSL bị
ghi trùng mỗi bước hai lần do đọc cả log lẫn records.txt; đã bỏ trùng khi tính bảng dưới, và đã sửa kernel).

| Mô hình | HTER (%) chọn theo quy tắc của mã | AUC (%) chọn theo quy tắc của mã | HTER (%) bước cuối | AUC (%) bước cuối | HTER (%) trung bình 12 lần đánh giá |
|---|---|---|---|---|---|
| FSL (Cao & Ma) | **7,06 ± 2,07** | **96,89 ± 0,40** | 18,09 ± 4,33 | 89,84 ± 3,17 | **14,26** |
| ResNet-18 thường | 12,84 ± 3,44 | 94,65 ± 2,69 | 17,59 ± 4,58 | 90,51 ± 2,94 | 19,22 |

Trung bình ± độ lệch chuẩn mẫu (chia n−1) qua 3 seed. "Quy tắc của mã": giữ lần đánh giá có AUC trừ HTER lớn nhất **trên chính tập
test**, đúng như engine gốc làm; cách này nhìn vào tập test nên lạc quan. "Bước cuối": không nhìn tập test.

## Đọc kết quả

- Cột "chọn theo quy tắc của mã": FSL tốt hơn ở cả 3 seed. Nhưng quy tắc này chọn checkpoint bằng tập test.
- Bước cuối (không nhìn tập test): hai mô hình **ngang nhau** (18,09% so với 17,59%; chênh lệch nhỏ hơn độ lệch chuẩn).
- Trung bình qua 12 lần đánh giá, theo từng seed (HTER %):

  | Seed | FSL | ResNet-18 |
  |---|---|---|
  | 2022 | 15,96 | 17,73 |
  | 2023 | 14,49 | 13,72 |
  | 2024 | 12,33 | 26,22 |

  Khoảng cách 5 điểm ở cột cuối bảng trên chủ yếu do seed 2024 của ResNet-18 không ổn định (có lúc HTER 46,8%);
  ở seed 2023 ResNet-18 còn tốt hơn. Với 3 seed, **chưa đủ bằng chứng nói FSL tốt hơn** trên NUAA.
- Cả hai dao động mạnh giữa các lần đánh giá (FSL seed 2022: HTER từ 8,2% lên 40,8% sau 250 bước), dấu hiệu quá khớp
  trên tập huấn luyện nhỏ (danh sách train chính thức chỉ gồm người 0001 đến 0009).
- Đây **không phải** tái lập Bảng 1 của bài báo: NUAA chỉ có tấn công ảnh in, train và test cùng một bộ dữ liệu.

## Hạn chế của lần chạy này (đã sửa trong mã, cần chạy lại khi có quota GPU, 14/11)

- **Seed của FSL chưa thật sự khác nhau.** Engine gốc gọi `fixed_randomness(seed=42)` sau khi dựng dữ liệu và mô hình,
  nên ở 3 lần chạy FSL, thứ tự lấy mẫu, tăng cường dữ liệu và mặt nạ DFM giống hệt nhau; chỉ khởi tạo phần đầu mô hình
  khác. Độ lệch chuẩn của FSL vì vậy bị đánh giá thấp so với ResNet-18 (vốn đổi seed toàn bộ). Kernel đã được sửa để
  đổi cả seed này (`nuaa_main.py`).
- **Bộ tối ưu của ResNet-18 chưa khớp FSL:** FSL dùng AdamW có `amsgrad` và không phạt weight decay lên tham số một
  chiều; baseline dùng AdamW thường. Đã sửa (`erm_resnet18.py`).
- Dấu ± là độ lệch chuẩn mẫu (chia cho n − 1 = 2), thống nhất với slide (`slides/make_numbers.py`). Bản đầu của
  file này dùng độ lệch chuẩn tổng thể (chia cho 3), nhỏ hơn khoảng 18%.

## Để demo

Checkpoint FSL seed 2022 (lần đánh giá tốt nhất, bước 2250): `fsl_nuaa_best_s2022.bin` (48 MB, không đưa vào git;
lấy lại bằng `kaggle_pool.py output hnhhctiliu/biometrics-s2-nuaa <dir>`):

    python seminar2/demo/infer.py --repo docs/UniDefense --ckpt seminar2/results/nuaa_20261111/fsl_nuaa_best_s2022.bin --webcam 0

## Kiểm demo (2026-11-12, kernel `daosyduyminh/biometrics-s2-democheck-cpu`, CPU)

Chạy đúng mã demo (`seminar2/demo/infer.py`) với checkpoint trên, chấm toàn bộ 12.614 ảnh NUAA. Kết quả ở
`../democheck_20261112/demo_check.json`.

| Ngưỡng quyết định | APCER (giả bị nhận là thật) | BPCER (thật bị từ chối) | HTER |
|---|---|---|---|
| 0,5 (mặc định của demo) | 26,58% | 0,00% | 13,29% |
| 0,057, chọn tại điểm EER trên tập **train** | 15,93% | 0,00% | **7,97%** |
| chọn tại điểm EER trên tập test (lạc quan, như mã gốc) | 7,78% | 7,76% | 7,77% |

AUC trên test: 97,34%, khớp lần đánh giá chọn checkpoint lúc huấn luyện (97,0%). Trên tập train mô hình gần như
không sai (HTER 0%, AUC 1,0; chạy lại 22/12, xem `../../lanes/minh/issue17/RESULT.md`), tức đã học thuộc, nên ngưỡng train rất thấp (0,057). Ở mọi ngưỡng, lỗi chủ yếu là
**để lọt ảnh giả**, không phải từ chối người thật: đúng loại lỗi chương 20 cảnh báo là nguy hiểm cho an ninh.
Lưu ý: checkpoint này vẫn được chọn bằng tập test (quy tắc của mã gốc), nên cả ba dòng đều hơi lạc quan.

Lệnh demo trên hai ảnh test chạy đúng: ảnh thật cho xác suất giả 0,000 (LIVE), ảnh giả 0,996 (SPOOF). Ảnh minh họa
12 khuôn mặt (`demo_grid.jpg`, đoán đúng cả 12 ở ngưỡng train) không đưa vào git vì điều khoản NUAA cấm phát tán dữ liệu;
lấy lại bằng `kaggle_pool.py output daosyduyminh/biometrics-s2-democheck-cpu <dir>`. Dùng demo với ngưỡng train:

    python seminar2/demo/infer.py --repo docs/UniDefense --ckpt <fsl_nuaa_best_s2022.bin> --threshold 0.057 --webcam 0
