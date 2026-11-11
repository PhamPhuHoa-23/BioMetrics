# Kết quả nhánh dữ liệu mở: NUAA (Kaggle T4, 2026-11-11)

Kernel `hnhhctiliu/biometrics-s2-nuaa`, 1 × Tesla T4, 1,46 giờ. Mã gốc UniDefense commit `6213c4e` đã vá
(`seminar2/patches/apply_compat.py`). Dữ liệu: NUAA Detectedface, danh sách train/test chính thức
(train 1.743 thật + 1.748 giả; test 3.362 thật + 5.761 giả), tính chỉ số theo từng ảnh.
3.000 bước, 20 ảnh mỗi bước, đánh giá mỗi 250 bước (12 lần), 3 seed (2022, 2023, 2024). Chỉ số và ngưỡng theo mã
gốc (`cal_metrics`, ngưỡng EER chọn trên tập test). Số liệu thô: `nuaa_results.json` (danh sách `evals` của FSL bị
ghi trùng mỗi bước hai lần do đọc cả log lẫn records.txt; đã bỏ trùng khi tính bảng dưới, và đã sửa kernel).

| Mô hình | HTER (%) chọn theo quy tắc của mã | AUC (%) chọn theo quy tắc của mã | HTER (%) bước cuối | AUC (%) bước cuối | HTER (%) trung bình 12 lần đánh giá |
|---|---|---|---|---|---|
| FSL (Cao & Ma) | **7,06 ± 1,69** | **96,89 ± 0,33** | 18,09 ± 3,53 | 89,84 ± 2,59 | **14,26** |
| ResNet-18 thường | 12,84 ± 2,81 | 94,65 ± 2,20 | 17,59 ± 3,74 | 90,51 ± 2,40 | 19,22 |

Trung bình ± độ lệch chuẩn qua 3 seed. "Quy tắc của mã": giữ lần đánh giá có AUC trừ HTER lớn nhất **trên chính tập
test**, đúng như engine gốc làm; cách này nhìn vào tập test nên lạc quan. "Bước cuối": không nhìn tập test.

## Đọc kết quả

- FSL học được trên mặt người thật và nhìn chung tốt hơn ResNet-18 thường: trung bình qua mọi lần đánh giá HTER thấp
  hơn khoảng 5 điểm (14,26% so với 19,22%), và đỉnh tốt nhất cao hơn ở cả 3 seed.
- Nhưng ở bước cuối, hai mô hình **ngang nhau** (18,09% so với 17,59%, chênh lệch nhỏ hơn độ lệch chuẩn). Lợi thế
  của FSL ở cột "quy tắc của mã" một phần đến từ việc chọn checkpoint bằng tập test.
- Cả hai dao động mạnh giữa các lần đánh giá (FSL seed 2022: HTER từ 8,2% lên 40,8% chỉ sau 250 bước), dấu hiệu quá
  khớp trên tập huấn luyện nhỏ (9 người). Đây là thêm một lý do để báo cáo nhiều seed và không tin một con số đơn lẻ.
- Đây **không phải** tái lập Bảng 1 của bài báo: NUAA chỉ có tấn công ảnh in, train và test cùng một bộ dữ liệu.

## Để demo

Checkpoint FSL seed 2022 (lần đánh giá tốt nhất, bước 2250): `fsl_nuaa_best_s2022.bin` (48 MB, không đưa vào git;
lấy lại bằng `kaggle_pool.py output hnhhctiliu/biometrics-s2-nuaa <dir>`):

    python seminar2/demo/infer.py --repo docs/UniDefense --ckpt seminar2/results/nuaa_20261111/fsl_nuaa_best_s2022.bin --webcam 0

Ngưỡng 0,5 trong demo chỉ là mặc định; với checkpoint này nên chọn ngưỡng trên tập train của NUAA.
