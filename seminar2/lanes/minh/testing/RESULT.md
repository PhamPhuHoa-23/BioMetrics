# Test toàn bộ code và phân tích lỗi (22/12/2026)

**Kết luận.** Các con số trong báo cáo cuối kỳ mà nhóm tính lại được đều giữ nguyên sau khi sửa lỗi. Lỗi nặng nhất nằm ở bản demo: người gọi API trực tiếp có thể ghi danh một ảnh tấn công. Lỗi này đã sửa. Hai số trong một ghi chú nội bộ phải sửa (HTER 0,565 thành 0,557 và 0,575 thành 0,569).

Chạy lại tất cả: `sh seminar2/lanes/minh/testing/run_all.sh`

## 1. Đã test bằng những cách nào

| cách | kiểm tra gì | kết quả |
|---|---|---|
| Bộ test có sẵn (15 file) | hành vi từng phần | 102 test qua, thêm một script kiểm tra băng tần của Quý; 1 test phụ thuộc máy (issue #9) |
| Lean 4 (`lean/Oracle.lean`) | mô hình chuẩn của AUC, APCER, BPCER, HTER, EER, BPCER@APCER trên số nguyên, không có sai số làm tròn | so với Python trên 1500 ca ngẫu nhiên nhiều điểm trùng; tìm ra 2 lỗi về EER |
| Hypothesis và scikit-learn (`test_properties.py`) | tính chất phải đúng với mọi đầu vào; gọi thử server demo với dữ liệu ngẫu nhiên | qua hết sau khi sửa |
| Test hồi quy (`test_regressions.py`) | mỗi lỗi đã xác nhận có một test | trên bản cũ 29 / 31 ca hỏng, bản mới qua hết |
| Mutation test (`mutation.py`) | cố ý cài lỗi nhỏ vào code xem test có phát hiện không | xem mục 4 |
| ruff, pyright, bandit, vulture | lỗi tĩnh, bảo mật, code thừa | không lỗi nào cần sửa; tên biến báo thiếu là biến được chèn lúc dựng kernel |
| Tính lại số đã công bố | chạy lại các script tổng hợp trong một bản sao rồi so với file đã commit | xem mục 3 |

Lean còn **chứng minh** (không chỉ thử) các điều sau: đổi vai hai lớp thì AUC thành 1 - AUC kể cả khi có điểm trùng; AUC không đổi qua phép biến đổi tăng; tăng ngưỡng thì APCER không giảm và BPCER không tăng; ngưỡng NaN luôn cho "không lỗi nào". Chứng minh áp dụng cho mô hình Lean. Code Python chỉ được so sánh với mô hình đó, chưa được chứng minh.

**Chưa test:** huấn luyện đầy đủ trên GPU, các script chạy trên Kaggle (chỉ kiểm tra cú pháp), kịch bản quay video, độ chính xác của demo với webcam thật.

## 2. Lỗi tìm được

| mã | nơi | lỗi | hậu quả | trạng thái |
|---|---|---|---|---|
| S1 | demo server | ngưỡng PAD NaN hoặc lớn hơn 1 | ảnh tấn công được ghi danh | đã sửa, #6 |
| S2 | demo server | mô hình trả điểm NaN | ảnh được coi là thật và ghi danh | đã sửa, #6 |
| S3, S4 | demo server | file rỗng, ảnh vài pixel | lỗi 500 | đã sửa, #6 |
| S5 | demo server | ngưỡng so khớp dưới -1 hoặc NaN | chấp nhận mọi người, hoặc lỗi 500 | đã sửa, #6 |
| S6 | demo server | tên có khoảng trắng ở đầu | ghi danh được nhưng không xác thực được | đã sửa, #6 |
| S7, S8 | kho mẫu khuôn mặt | vector hỏng; tắt máy giữa lúc ghi | hỏng mẫu của người đó, hoặc hỏng cả file | đã sửa, #6 |
| M1 | `eval/metrics.py` | ngưỡng NaN | HTER = 0, trông như hoàn hảo | đã sửa, #7 |
| M2 | `eval/metrics.py` | so hai ngưỡng hoà nhau bằng số thực | HTER tại EER bị cao hơn ở 12 / 600 ca | đã sửa, #7 |
| M3 | `eval/metrics.py` | tiêu chí "apcer" dùng luật `<=` | tỷ lệ báo ra không khớp ngưỡng trả về | đã sửa, #7 |
| M4 đến M6 | `eval/metrics.py` | nhãn lẻ, điểm NaN, điểm rất lớn | tính ra số sai mà không báo | đã sửa, #7 |
| A1 đến A3 | `eval/aggregate_runs.py` | danh sách ảnh khác nhau, thiếu báo cáo | ghép sai cặp; thiếu dữ liệu thành số 0 | đã sửa, #7 |
| P1, P2 | `posthoc/core.py` | thiếu lớp; momentum không được trả lại | lỗi khó hiểu; mô hình bị đổi cấu hình | đã sửa, #7 |
| E1 | `target_threshold.py`, `demo_check_main.py` | `roc_curve` bỏ bớt ngưỡng | ngưỡng EER chưa tốt nhất ở 74 / 300 ca | đã sửa, #7 |
| E2 | `quy/sim_batch_dependence.py` | như E1 | số ảnh đổi quyết định ở ngưỡng EER bị thấp | chờ Quý, #8 |
| R1 | `replicate_gap.py` | bản trong git thiếu kernel E2 | không tạo lại được `e2/replicate_gap.json` | đã sửa, kết quả trùng khít |
| T1 | `nguyen/test_lane_nguyen.py` | cần albumentations nhưng không khai báo | test hỏng trên máy chưa cài | chờ Nguyên, #9 |

Các điểm nhỏ còn lại ở #10.

## 3. Ảnh hưởng tới số đã công bố

- Ngưỡng EER theo cách cũ và cách mới trùng nhau trên cả 420 bộ điểm đã lưu, nên M2 chưa từng làm sai số nào.
- Mọi lần chạy trong cùng một đợt dùng đúng cùng danh sách ảnh, nên A1 và A2 cũng chưa gây hại.
- Bootstrap post-hoc (2000 lần) chạy lại với code đã sửa: trùng khít file đã commit. Bảng theo seed của H3, E2, E3, K3 và các bảng HTER cũng trùng. Khoảng tin cậy bootstrap 2000 lần của bốn đợt này cũng đã chạy lại và trùng (`../issue17/RESULT.md`).
- Ngưỡng 0,057 của demo lấy từ code có lỗi E1. Đã chạy lại trên Kaggle với code đã sửa: ngưỡng không đổi (`../issue17/RESULT.md`).
- Q3 của Quý: tại ngưỡng EER đúng, số ảnh FSL đổi quyết định là 5, 5, 4, 3 thay vì 2, 3, 1, 2 (tính từ điểm đã làm tròn). Kết luận của Q3 mạnh hơn chứ không yếu đi.

## 4. Vì sao test cũ bỏ sót

Cài 309 lỗi nhỏ ngẫu nhiên vào ba module lõi:

| module | số lỗi cài | test cũ bắt được | thêm nhờ test mới | còn sót |
|---|---|---|---|---|
| `eval/metrics.py` | 141 | 81 | 36 | 24 |
| `posthoc/core.py` | 90 | 71 | 14 | 5 |
| `demo/verify.py` | 78 | 43 | 23 | 12 |
| tổng | 309 | 195 (63%) | 73 | 41 (13%) |

Các lỗi còn sót chủ yếu thuộc phần đo thời gian, kiểm tra đầu vào, hoặc thay đổi không ảnh hưởng kết quả (`mutation.json` có danh sách). Tỷ lệ này là thước đo độ kỹ của test, không phải xác suất code đúng.

Lỗi thật chia thành ba kiểu:

1. **Giá trị không hợp lệ đi qua âm thầm** (S1, S2, S5, S7, M1, M4, M6, A3, P1). Test cũ chỉ dùng đầu vào đẹp. NaN nguy hiểm nhất vì mọi phép so với NaN đều sai, nên code "chỉ chặn khi điểm cao" thành ra cho qua.
2. **Cùng một quy tắc được viết ở nhiều nơi** (M3, E1, E2, S6). Có 8 bản AUC và 4 cách tìm EER. Cả 8 bản AUC đều đúng, còn 3 trong 4 cách tìm EER thì chưa tối ưu. So từng bản với một mô hình chuẩn mới thấy.
3. **Giả định đúng nhưng không được kiểm tra** (A1, A2, R1, T1): cùng danh sách ảnh, file trong git là bản mới nhất, máy nào cũng có đủ thư viện.

## 5. Phân tích lỗi của mô hình: lỗi có lặp lại không

Phần này bổ sung cho `notes/error_analysis_e1.md`. Trên 137 mẫu Unidata/Axon, đếm số mẫu bị phân loại sai ở **cả ba seed** (`error_persistence.py`):

| nhóm (số mẫu) | ResNet-18: sai cả ba, so với kỳ vọng nếu lỗi ngẫu nhiên | FSL: sai cả ba, so với kỳ vọng |
|---|---|---|
| mặt thật, ảnh (40) | 13, kỳ vọng 3,6 | 15, kỳ vọng 3,3 |
| mặt thật, video (35) | 24, kỳ vọng 15,5 | 22, kỳ vọng 12,2 |
| tấn công, ảnh (20) | 9, kỳ vọng 3,8 | 6, kỳ vọng 2,8 |
| tấn công, video (42) | 11, kỳ vọng 2,5 | 20, kỳ vọng 9,8 |

Lỗi không ngẫu nhiên: 57 mẫu làm ResNet-18 sai ở cả ba seed, 63 mẫu làm FSL sai ở cả ba seed, và 50 mẫu là chung của hai mô hình. Đổi seed hay đổi kiến trúc vẫn sai ở gần như cùng những mẫu đó. Điều này gợi ý nguyên nhân nằm ở dữ liệu huấn luyện hơn là ở kiến trúc, khớp với việc FSL không hơn ResNet-18 khi chéo miền. Mẫu nhỏ và chỉ có ba seed, nên đây là quan sát, chưa phải bằng chứng nhân quả.
