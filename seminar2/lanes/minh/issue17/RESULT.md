# Kết quả issue #17 (Minh, 22/12/2026)

Tóm tắt: ngưỡng demo giữ nguyên 0,057. Không số nào trong báo cáo cuối kỳ, slide hay demo phải sửa. Quý có thể quay video.

## 1. Ngưỡng 0,057 của demo

Chạy lại `seminar2/kaggle/demo_check_main.py` với code đã sửa trên Kaggle CPU (`vkhoinguyen/bm-democheck-v2`, private), chấm đủ 12.614 ảnh NUAA. Checkpoint đúng là file demo đang dùng (sha256 `942e7b1b...`).

| | bản 12/11 | bản chạy lại |
|---|---|---|
| ngưỡng EER trên tập học | 0,0574848 | 0,0574848 |
| tập thử tại ngưỡng đó: APCER / BPCER / HTER | 15,93% / 0% / 7,97% | 15,93% / 0% / 7,97% |
| tập thử tại 0,5: APCER / HTER | 26,58% / 13,29% | 26,58% / 13,29% |
| AUC tập thử | 97,34% | 97,34% |
| tập học tại ngưỡng đó: APCER | 0,06% (sót 1 ảnh) | 0% |
| EER chọn trên tập thử: APCER / HTER | 7,79% / 7,78% | 7,78% / 7,77% |

Hai dòng cuối lệch đúng một ảnh. Lý do: bản 12/11 so điểm bằng `>` thay vì `>=`, nên ảnh có điểm bằng đúng ngưỡng bị tính là lọt. Hai số này chỉ nằm ở `seminar2/results/nuaa_20261111/RESULTS.md`, đã sửa ở đó. Làm tròn 0,0574848 thành 0,057 trong demo chỉ đổi 1 trong 5.761 ảnh giả của tập thử (lọt 917 thay vì 918).

**Điểm cần biết khi vấn đáp.** Trên tập học, ảnh thật cao nhất có điểm 0,0093 và ảnh giả thấp nhất có điểm 0,0575. Mọi ngưỡng nằm giữa hai số này đều tách đúng 100% tập học. Quy tắc EER lấy đầu trên của khoảng, nên con số 0,057 do đúng một ảnh giả quyết định (ảnh giả thấp thứ hai đã là 0,686). Nếu lấy đầu dưới, tập thử lọt 667 ảnh giả thay vì 917, nhưng chặn nhầm 17 trên 3.362 người thật. Đây là minh họa, không dùng để chọn lại ngưỡng, vì chọn theo tập thử là nhìn trước đáp án.

File: `demo_check.json`, `demo_scores.json.gz` (tên file, nhãn, điểm của từng ảnh; không có ảnh).

## 2. Điểm dự đoán của E1 và H3

Đã commit 12 file `predictions.json.gz` (5,8 MB) trong `e1/` và `h3/`. Đã đọc hết các trường: chỉ có nhãn, điểm, loại tấn công, mã mẫu, tên file, nguồn và số khuôn mặt. Không có ảnh, không có đường dẫn máy cá nhân.

Điểm của E2, E3, K3 (khoảng 13 MB) chưa đưa lên, vì ngoài phạm vi issue.

## 3. Bootstrap đủ 2000 lần

Chạy lại bằng code đã sửa, so từng giá trị trong phần so sánh theo cặp (`paired`) và theo cấu hình (`per_config`) với `summary.json` đã commit:

| đợt | số phép so sánh | khác biệt |
|---|---|---|
| H3 | 5 | 0 |
| E2 | 5 | 0 |
| E3 | 5 | 0 |
| K3 | 20 | 6 giá trị ở khoảng tin cậy t, lệch tối đa 6e-17 (làm tròn của máy) |

Khoảng tin cậy bootstrap trùng khít ở cả 35 phép.

## 4. `requirements.txt`

Đã thêm `hypothesis>=6.100` dưới mục Testing.
