# Kết quả NUAA lần 2 (v2): đã sửa seed và bộ tối ưu (Kaggle CPU, 2026-11-12)

> Lần 2, 3 seed. Đã gộp vào kết quả 8 seed chính thức: `../nuaa_seeds_20261113/RESULTS.md` (kết luận "FSL ổn định hơn" ở đây không đứng vững khi có 8 seed).

Sáu kernel CPU, mỗi kernel một mô hình và một seed (không tốn quota GPU):
`trngbotrn/…-fsl-2022`, `kakagotto/…-fsl-2023`, `minh2duy/…-fsl-2024`, `trngthtnhi/…-erm-2022`,
`tonngohan/…-erm-2023`, `chunaiu/…-erm-2024` (tiền tố `biometrics-s2-nuaa-cpu`). Mã gốc UniDefense commit `6213c4e`,
4 chỗ vá như lần 1, thêm 5 chỗ chỉ để chạy được trên CPU (bỏ SyncBN, cuda thành cpu, nccl thành gloo); không đổi
thuật toán. Giao thức giữ nguyên lần 1 (`../nuaa_20261111/RESULTS.md`): danh sách train/test chính thức của NUAA, 3.000
bước, đánh giá mỗi 250 bước, chỉ số theo từng ảnh. Thời gian huấn luyện: FSL 443 đến 479 phút, ResNet-18 246 đến
290 phút. Số liệu: `summary.json` (sinh bởi `aggregate.py` từ các thư mục kernel).

Hai điểm khác lần 1:
1. **Seed thật sự khác nhau:** kernel đổi cả `fixed_randomness(seed=42)` của engine, nên thứ tự lấy mẫu, tăng cường
   dữ liệu và mặt nạ DFM khác nhau giữa các seed (lần 1 chỉ khác phần khởi tạo).
2. **Baseline công bằng:** ResNet-18 dùng đúng bộ tối ưu của FSL (AdamW có `amsgrad`, không phạt weight decay lên
   tham số một chiều).

| Mô hình | HTER (%) chọn theo quy tắc của mã | AUC (%) chọn theo quy tắc của mã | HTER (%) bước cuối | AUC (%) bước cuối | HTER (%) trung bình 12 lần đánh giá |
|---|---|---|---|---|---|
| FSL (Cao & Ma) | 8,83 ± 2,38 | 96,06 ± 1,64 | **12,97 ± 0,70** | **92,95 ± 0,34** | **13,95** |
| ResNet-18 thường | 8,87 ± 1,80 | 96,41 ± 1,62 | 19,76 ± 14,36 | 87,50 ± 13,29 | 16,91 |

Trung bình ± độ lệch chuẩn mẫu (chia n−1) qua 3 seed. "Quy tắc của mã": lần đánh giá có AUC trừ HTER lớn nhất trên
chính tập test (lạc quan). "Bước cuối": bước 3.000, không nhìn tập test.

Theo từng seed (HTER %):

| Seed | FSL, quy tắc của mã (bước) | ResNet-18, quy tắc của mã (bước) | FSL, bước cuối | ResNet-18, bước cuối |
|---|---|---|---|---|
| 2022 | 9,51 (1.250) | 9,62 (3.000) | 12,27 | **9,62** |
| 2023 | 10,79 (2.500) | 6,82 (1.000) | 13,67 | **13,47** |
| 2024 | 6,18 (1.250) | 10,16 (500) | **12,98** | 36,20 |

## Đọc kết quả

- **Khi so sánh công bằng, FSL không chính xác hơn ResNet-18 trên NUAA.** Theo quy tắc của mã, hai mô hình ngang nhau
  (8,83% so với 8,87%). Khoảng cách 5,8 điểm ở lần 1 (7,06% so với 12,84%) phần lớn đến từ bộ tối ưu của baseline
  chưa khớp: sửa bộ tối ưu, HTER của ResNet-18 giảm từ 12,84% xuống 8,87%.
- **Điểm FSL hơn là độ ổn định.** Ở bước cuối, ba seed FSL nằm trong khoảng 12,3% đến 13,7% (độ lệch chuẩn 0,70
  điểm); ResNet-18 dao động từ 9,6% đến 36,2%. Nhưng ở 2 trong 3 seed, ResNet-18 bước cuối còn tốt hơn FSL; trung bình
  của ResNet-18 kém hơn là do một seed sụp. Với 3 seed, đây là **xu hướng**, chưa phải kết luận thống kê.
- Cách đọc hợp với thiết kế của FSL: DFM và SIM nhằm chống phụ thuộc vào một dải tần hay phong cách cụ thể, tức là
  điều chuẩn (regularization); trên một bộ dữ liệu nhỏ, cùng miền như NUAA, điều chuẩn thể hiện ở chỗ ít sụp hơn,
  không phải ở điểm tốt nhất cao hơn. Phép thử đúng cho FSL là khác miền (`../crossdata_v2_20261112/`).
- So với lần 1, độ lệch chuẩn của FSL theo quy tắc của mã tăng nhẹ (2,07 lên 2,38) vì seed giờ đổi cả thứ tự dữ liệu
  và mặt nạ DFM, đúng như dự đoán ở phần hạn chế của lần 1.

## Ghi chú khi đọc log

Dòng tiến trình của mã gốc in `Spat 0.0000, Freq 0.0000` suốt quá trình huấn luyện FSL. Đây chỉ là lỗi hiển thị:
dòng in đọc khóa `real_rec_loss` và `real_freq_loss`, còn hàm `train_fsl_model` ghi khóa `real_lf_loss` và
`fake_lf_loss`. Loss tái tạo tần số vẫn được cộng vào loss tổng (`lambda_lf` = 1,0 trong `model_fsl.yml`).
Lưu ý thêm: mã cộng loss tái tạo cho **cả** mẫu thật và mẫu giả với cùng trọng số.

## Checkpoint

Seed 2022, cả bốn bản (FSL và ResNet-18, chọn theo mã và bước cuối) nằm trong dataset Kaggle riêng tư
`daosyduyminh/biometrics-s2-nuaa-v2-ckpt` (không đưa vào git). Demo vẫn dùng checkpoint lần 1
(`daosyduyminh/biometrics-s2-fsl-nuaa-ckpt`), vì các kiểm tra demo và web đã chạy trên bản đó.
