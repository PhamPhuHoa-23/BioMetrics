# Tiền đăng ký E1 (M3): `fsl_official` và `erm` trên SynthASpoof, 3 seed

Viết và commit trước khi chạy lượt đầy đủ nào. Nội dung dưới đây không đổi sau kết quả đầu tiên; mọi thay đổi ghi ở mục "Sửa đổi" cuối file kèm ngày và lý do, giữ nguyên bản gốc. Lượt dài chỉ bắt đầu khi Hòa trả lời "chạy".

## 1. So sánh gì

| Cấu hình | `--model` | Mô tả |
|---|---|---|
| FSL gốc | `fsl_official` | Mã gốc `docs/UniDefense` ở commit `6213c4e` (lớp `FSL`, `OriginalTripletLoss`), dùng như thư viện. Không có cờ ablation, không vá `ablation_switches.py`. |
| ResNet-18 ERM | `erm` | `torchvision` ResNet-18 khởi tạo ImageNet, một lớp `Linear(512, 2)`, cùng bộ tối ưu, cùng dữ liệu. |

Seed huấn luyện 2022, 2023, 2024 (`--seed`), chia dữ liệu cố định `--split-seed 2022` cho cả 6 lượt. Tổng **6 lượt**.

Lượt của Kiệt (lane `kiet`, cấu hình `full`) dùng cùng mã, cùng bước, cùng tệp hộp mặt, nên đối chứng của nhóm là cặp `fsl_official` này; hai lane không dùng chung checkpoint.

## 2. Giao thức cố định (giống PREREG của lane Kiệt)

- `SynthASpoof.zip` 103.797 ảnh, chia 70/15/15 theo danh tính (`--split-seed 2022`), 0 trùng người.
- Hộp mặt MTCNN: `data/synthaspoof_mtcnn_boxes.json.gz` (103.797 khóa, cùng nội dung với kernel `boymagic/bm-fin-boxes`), cắt 1,3x, `min_prob 0.9`, chạy với `--require-boxes --expected-box-keys 103797`. SHA-256 ghi trong `RUN.md`.
- **4.000 bước** (mặc định của `train_synthaspoof.py`, bằng số bước PREREG lane Kiệt), batch 40, AdamW lr 1e-4 (`amsgrad`, weight decay 5e-5 trên trọng số), `lambda_lf 1,0`, `lambda_triplet 0,1`, khởi tạo ImageNet ResNet-18, đánh giá dev mỗi 500 bước (tối đa 4.000 ảnh dev).
- Môi trường: Kaggle 2x Tesla T4, PyTorch hiện hành, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (tệp `resnet18-5c106cde.pth` định dạng cũ), đã xác nhận bằng dòng `nvidia-smi -L` trong `progress.log`.

## 3. Checkpoint, ngưỡng, chỉ số

- Checkpoint chính: bước cuối (`final`). `best_dev` chỉ là phụ.
- Ngưỡng: điểm EER trên tập `dev` của chính checkpoint đó, áp nguyên cho mọi tập đánh giá (không chọn ngưỡng trên tập đang chấm).
- Chỉ số tính bằng `seminar2/eval/metrics.py` (qua `train_synthaspoof.py`).
- **Chỉ số chính (theo issue #3): AUC chéo miền**, trên hai tập:
  1. Unidata/Axon (75 thật, 62 giả), khóa `crossdata_unidata_axon`.
  2. NUAA test (9.123 ảnh, `Detectedface`), khóa `crossdata_nuaa`.
- Chỉ số phụ: HTER tại ngưỡng dev, worst-case APCER (ISO/IEC 30107-3), BPCER@APCER 5 %, TPR@FPR 5 % và 1 %, AUC trong miền (test 15.570 ảnh, dự kiến bão hòa gần 1,0 nên không dùng để so sánh).

## 4. Thống kê và quy tắc kết luận

- Mỗi mô hình báo từng seed cạnh trung bình ± độ lệch chuẩn (n = 3).
- Hiệu `fsl_official - erm`: bootstrap hai tầng (seed, rồi ảnh), 2.000 lần lấy mẫu, khoảng tin cậy 95 %, `paired_cluster_bootstrap_ci` trong `aggregate_runs.py`.
- Khoảng tin cậy chứa 0 thì ghi "chưa phát hiện khác biệt", không ghi "bằng nhau". Với 3 seed và 137 ảnh Unidata/Axon, khoảng có thể rộng; khi đó nói thẳng là không đủ lực thống kê.
- Số đo tốc độ và chi phí GPU của smoke không đi vào bảng kết quả.

## 5. Điều kiện coi là lượt lỗi và chạy lại

Lượt có mã thoát khác 0, `results.json` thiếu khóa `crossdata_unidata_axon` hoặc `crossdata_nuaa`, `box_key_count != 103797`, hoặc `nvidia-smi -L` không thấy GPU. Lỗi hạ tầng (hết hạn mức, bị ngắt) chạy lại cùng cấu hình và cùng seed, ghi vào `RUN.md`; không đổi cấu hình để lượt chạy qua.

## Sửa đổi
- 18/12/2026, trước mọi lượt dài: Kaggle gắn `synthaspoof_mtcnn_boxes.json.gz` từ Dataset thành `synthaspoof_mtcnn_boxes.json` (xác nhận bằng `datasets files` và so SHA-256 nội dung giải nén). Kernel M2/M3 tìm cả hai đuôi và kiểm SHA-256 nội dung trước khi huấn luyện; dữ liệu, tọa độ hộp và giao thức không đổi. Smoke cũ `bm-minh-smoke` đang chờ với glob chỉ nhận `.gz`; không xem nó là lượt hợp lệ.
- 18/12/2026, trước mọi lượt dài: với ba seed, khoảng bootstrap hai tầng có thể báo quá nhiều khác biệt giả trên tập NUAA lớn vì phần tái lấy mẫu ảnh gần như triệt tiêu. Chỉ kết luận chiều khác biệt AUC nếu **cả** khoảng bootstrap hai tầng và khoảng t ghép cặp theo ba seed cùng loại 0 về một phía; vẫn báo cả hai khoảng. Chênh lệch nhỏ và khoảng chứa 0 được ghi "chưa phát hiện khác biệt". Giữ nguyên sáu lượt, dữ liệu, chỉ số chính và ngưỡng.


## Amendment 2026-12-19: data source
The registered zip (Nguyên, SHA-256 08a1422c...) is unreadable from live accounts (HTTP 403). The same public Drive file from the official README was fetched by `vkhoinguyen/bm-synthaspoof-fetch`; junk removed, 103,797 PNG, per-folder counts identical, SHA-256 02c3e1a8cdb6cf2349a802115374445f689fd28d37c1ceaadd17df340b57f66c. Splits are by identity stem, so the repack does not change them. Protocol, seeds and steps are unchanged.
