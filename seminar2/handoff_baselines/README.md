# Chạy lại các phương pháp được bài báo so sánh (Bảng 1 của Cao & Ma, WACV 2025)

Mục tiêu: một bảng giống Bảng 1 của bài báo (cùng tên phương pháp, cùng protocol leave-one-dataset-out), chạy trên dữ liệu của nhóm.
Protocol: huấn luyện trên 3 trong 4 bộ {OULU-NPU, CASIA-FASD, MSU-MFSD, NUAA (thay Replay-Attack)}, test trên bộ còn lại; 4 miền đích; seed 2022, 2023, 2024, 2025 (làm được bao nhiêu seed thì báo bấy nhiêu, tối thiểu 2).
Số không cần giống bài báo. Giữ nguyên cấu hình mặc định của tác giả (kiến trúc, tốc độ học, số bước), chỉ đổi dữ liệu.

## Quy tắc bắt buộc
1. **Ngưỡng và checkpoint chọn trên tập val của các miền nguồn, không bao giờ trên miền đích** (code gốc của nhiều repo chọn trên đích; phải sửa lại). `make_baseline_data.py` đã tách sẵn val.
2. Dùng ảnh mặt đã cắt (256x256, RGB) từ `make_baseline_data.py`; không tự cắt lại.
3. Không đẩy dữ liệu mặt, file `.npz` ảnh, trọng số lên GitHub. Dataset Kaggle chỉ chia sẻ riêng trong nhóm.
4. Mỗi phương pháp xuất **một file điểm cho mỗi (miền đích, seed)**: `TENPHUONGPHAP_<đích>_s<seed>.npz`, khóa `score`, đủ N điểm cho TOÀN BỘ mặt theo thứ tự nối `ext.npz` rồi `ext2.npz` (cao = thật). Kiểm bằng `python check_scores.py <thư mục> --faces ext.npz,ext2.npz`. Hòa chấm tất cả bằng một script duy nhất.
5. Trong báo cáo ghi tên phương pháp, KHÔNG ghi mã thí nghiệm nội bộ. Ghi commit của repo gốc, những gì đã sửa để chạy được, và nếu phải bỏ qua chi tiết nào của tác giả thì nói rõ.
6. Mỗi người commit bằng tài khoản của mình; chạy trên Kaggle của mình.

## Dữ liệu
Kaggle (private): `haphmph/bio-ext-faces-private` (ext.npz), `haphmph/bio-ext2-faces-private` (ext2.npz). Hòa thêm bạn vào danh sách chia sẻ trên web.
`python make_baseline_data.py --faces ext.npz,ext2.npz --target msu --out data_msu.npz` (lặp cho casia, oulu, nuaa).

## Chia việc: chi tiết ở `sources.md` (link bài báo, link mã, ai chạy gì)
Lấy code: `bash clone_baselines.sh baselines` (đúng commit đã kiểm). Các phương pháp chưa có mã công khai thì tự cài lại phần lõi theo bài báo (quy tắc trong `sources.md`).
**Các bộ chạy đã được Hòa viết và chạy thử sẵn trong `seminar2/baselines/` (xem `README.md` và `STATUS.md` ở đó): chỉ cần pull, tải repo gốc bằng `clone_baselines.sh`, rồi `run_method.sh`.** Phương pháp chưa có bộ chạy (tự cài lõi) sẽ được thêm vào cùng thư mục.
| Người | Chạy bộ chạy có sẵn (`run_method.sh <tên>`) | Tự cài lõi (Hòa chuẩn bị bộ chạy) |
|---|---|---|
| Nguyên | ssdg, maddg, rfm | DR-MD-Net |
| Kiệt | ssan, safas, cdcn | NAS-FAS |
| Minh | lmfdpad, cfpad | AMEL, HPDR, SimSiam |
| Quý | patchnet | D2AM, DTN |
| Hòa | FSL, ResNet-18, ablation, phân tích phổ, bộ chấm điểm, anrl | UDG-FAS |
Mã của nhiều repo viết cho PyTorch 0.4/Python 3.6; khi chuyển sang PyTorch mới ghi lại những gì đã sửa.

## Mốc thời gian
- 22–24/12: dựng môi trường, chạy thử 1 miền đích với số bước ngắn, gửi Hòa thời gian đo được.
- 25–30/12: chạy đủ 4 miền đích, ít nhất 2 seed; gửi file điểm.
- 31/12: nộp Seminar 2 (phần này chỉ cần kế hoạch; số liệu là của đồ án cuối kỳ).
- 01–08/01: bù seed còn thiếu, các phương pháp còn lại; 09–15/01: viết báo cáo, quay video.
