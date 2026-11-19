# Ablation tần số và K=4 trên NUAA, 8 seed (2026-11-19)

Đăng ký trước khi chạy: `PREREG.md` (commit b3d9940). 13 kernel CPU Kaggle, đều chạy hết (rc 0, 12 lần đánh giá mỗi
kernel, 7,0 đến 8,6 giờ). Cùng giao thức với `../nuaa_seeds_20261113/`. Số liệu: `summary.json` (sinh bởi `aggregate.py`).
HTER tính bằng %, thấp là tốt. Hiệu số dương nghĩa là nhánh đó tệ hơn FSL gốc; khoảng tin cậy 95% bằng bootstrap trên
8 seed ghép cặp.

| Nhánh | HTER bước cuối | HTER chọn theo mã (nhìn tập test) | Seed sụp (trên 20%) |
|---|---|---|---|
| FSL gốc (K=3, có loss tần số) | 17,89 ± 10,15 | 7,65 ± 1,98 | 2 |
| Bỏ loss tần số (`lambda_lf = 0`) | 19,61 ± 10,99 | 7,17 ± 1,93 | 3 |
| K=4 như phụ lục | 13,93 ± 5,24 | 6,59 ± 2,40 | 2 |

| So với FSL gốc | Bước cuối | Chọn theo mã | Kết luận theo quy tắc đã đăng ký |
|---|---|---|---|
| Bỏ loss tần số | +1,72 (−8,48; 12,39) | −0,48 (−2,13; 1,66) | chưa phát hiện khác biệt |
| K=4 | −3,96 (−12,23; 3,62) | −1,06 (−2,44; 0,43) | chưa phát hiện khác biệt |

## Đọc kết quả

- **Trên NUAA, bỏ loss tần số không làm FSL kém đi một cách đo được.** Khoảng tin cậy chứa 0 ở cả hai cách chọn
  checkpoint. Đây không phải bằng chứng loss vô dụng: NUAA chỉ có ảnh in, một camera, nên chính lối tắt tần số mà bài
  báo nhắm tới có thể không gây hại ở đây. Muốn kiểm tra đúng ý bài báo cần học trên nhiều bộ nguồn (OCIM).
- **K=4 nhỉnh hơn K=3 nhưng chưa vượt nhiễu.** Ở chọn theo mã, K=4 tốt hơn ở 6/8 seed, khoảng tin cậy sát 0 (−2,44;
  0,43). Bước cuối dao động rất mạnh theo seed (từ −27,4 đến +10,6 điểm), nên trung bình −3,96 không đủ để kết luận.
- **Seed vẫn quyết định nhiều hơn thành phần.** Ví dụ seed 2023 bỏ loss tần số sụp 41,81%, seed 2029 bỏ loss lại tốt
  hơn bản gốc 22 điểm. Cùng bài học với chiến dịch 8 seed: không kết luận từ 3 seed.

## Giới hạn

- Chỉ NUAA (nhỏ, chỉ ảnh in); không thử khác bộ với các checkpoint này.
- Hai mô hình đi chung số seed nhưng không chung luồng lấy mẫu, nên hiệu số từng seed chỉ mang tính mô tả.
