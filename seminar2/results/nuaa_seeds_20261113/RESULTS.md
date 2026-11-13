# NUAA, 8 seed mỗi mô hình (2026-11-13)

Gộp lần chạy 2 (`../nuaa_v2_20261112/`, seed 2022 đến 2024) với chiến dịch CPU ngày 13/11 (seed 2025 đến 2029, cùng mã,
cùng cấu hình, ResNet-18 dùng đúng bộ tối ưu của FSL). Thêm một nhánh FSL với K=4 bước meta (cấu hình ở phụ lục bài
báo; bản phát hành dùng K=3) trên seed 2022 đến 2024. 13 kernel Kaggle CPU, mỗi kernel một seed; cả 13 chạy đủ 3.000
bước, 12 lần đánh giá, mã thoát 0, log không có lỗi hay NaN. Số liệu thô: `*/nuaa_results.json`; gộp: `aggregate.py`
sinh `summary.json`. HTER và AUC tính theo từng ảnh trên danh sách test chính thức của NUAA; ± là độ lệch chuẩn mẫu.

| | Số seed | Chọn theo mã: HTER | Chọn theo mã: AUC | Bước cuối: HTER | Trung vị | Khoảng | Seed sụp (trên 20%) |
|---|---|---|---|---|---|---|---|
| FSL (K=3) | 8 | 7,65 ± 1,98 | 96,53 ± 1,18 | 17,89 ± 10,15 | 13,32 | 9,68 đến 38,52 | 2 |
| ResNet-18 | 8 | 7,57 ± 2,16 | 97,47 ± 1,45 | 17,17 ± 10,06 | 13,41 | 8,59 đến 36,20 | 2 |
| FSL K=4 | 3 | 6,57 ± 2,09 | 97,40 ± 1,68 | 15,11 ± 6,69 | 15,17 | 8,39 đến 21,77 | 1 |

HTER bước cuối theo seed (%):

| Seed | 2022 | 2023 | 2024 | 2025 | 2026 | 2027 | 2028 | 2029 |
|---|---|---|---|---|---|---|---|---|
| FSL | 12,27 | 13,67 | 12,98 | **27,35** | 9,86 | 18,77 | 9,68 | **38,52** |
| ResNet-18 | 9,62 | 13,47 | **36,20** | 8,59 | 13,36 | **29,67** | 13,68 | 12,77 |
| FSL K=4 | 15,17 | 21,77 | 8,39 | | | | | |

## Đọc kết quả

- **FSL và ResNet-18 ngang nhau trên NUAA, ở cả mức trung bình lẫn độ ổn định.** Chọn theo mã: 7,65% so với 7,57%.
  Bước cuối: trung bình 17,89% so với 17,17%, trung vị 13,32% so với 13,41%. FSL tốt hơn ở 4 trong 8 seed.
- **Kết luận "FSL ổn định hơn" từ 3 seed không đứng vững.** Với 3 seed, FSL có SD 0,70 so với 14,36 của ResNet-18. Với
  8 seed, mỗi mô hình có 2 seed sụp, SD 10,15 so với 10,06; tỉ số SD là 1,01, khoảng tin cậy bootstrap 95% từ 0,24 đến
  5,65. Ba seed đầu của FSL tình cờ đều tốt. Đây là lý do nhóm chạy thêm seed trước khi đưa kết luận lên slide.
- **Sụp ở bước cuối là chuyện của huấn luyện trên NUAA, không riêng mô hình nào.** Ở mọi seed sụp, bước tốt nhất vẫn
  đạt HTER 5,5% đến 10,2%; mô hình đã học được, rồi trôi đi ở các bước sau. NUAA nhỏ nên một lần chạy dễ lệch.
- **K=4 chưa cho thấy khác biệt.** So với K=3 cùng seed: +2,90, +8,10, −4,59 điểm HTER bước cuối. Ba seed không đủ để
  nói K=4 tốt hơn hay kém hơn.
- Quy tắc chọn theo mã dùng chính tập test nên lạc quan; con số đáng tin hơn là bước cuối.

## Giới hạn

- Hai mô hình cùng số seed nhưng không cùng chuỗi lấy mẫu, nên so sánh từng seed chỉ mang tính mô tả.
- Checkpoint: GitHub Release `checkpoints-nuaa-20261113` (v2 chỉ lưu seed 2022; seed 2023, 2024 của v2 không có checkpoint).
