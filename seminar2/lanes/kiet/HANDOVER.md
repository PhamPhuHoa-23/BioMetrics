# Bàn giao phần Kiệt đã làm ngoài phần việc được giao (trả lời issue #2, mục 1)

Từ 17/12 tối, Kiệt dừng mọi việc dưới đây, không commit thêm. Người được giao (hoặc Hòa) quyết định giữ, dùng hay bỏ.

| Việc | Thuộc | Đã có gì | Ở đâu |
|---|---|---|---|
| Hộp mặt MTCNN SynthASpoof | N1 (Nguyên) | 103.797 khóa, 50 ảnh không thấy mặt, chỉ tọa độ | kernel `boymagic/bm-fin-boxes`; bản tải về `D:/tmp/bm-fin-pull/boxes/synthaspoof_mtcnn_boxes.json.gz` trên máy Kiệt. Nguyên cũng có bản riêng. Chờ Hòa chọn chỗ chia sẻ (issue #2, mục 4) |
| Đếm người trùng giữa tập train và test của NUAA | Q1 (Quý) | Kernel CPU chỉ đọc tệp danh sách `*.txt`, không mở ảnh. Kết quả: train 9 người, test 16 người, **cả 9 người của train đều có trong test** | kernel `trunkdabest/bm-ph-nuaa-audit` (riêng tư); JSON tải về `D:/tmp/bm-ph-pull/audit/nuaa_split_audit.json` trên máy Kiệt. Mã kernel không commit. Quý cần thì Kiệt gửi tệp, hoặc Quý tự làm lại |
| Nghiên cứu hậu kiểm trên checkpoint NUAA | không ai | Mã và PREREG đã push trước bản 2 (`seminar2/posthoc/`, `seminar2/results/posthoc_20261217/`); một kernel (`trunkdabest/bm-ph-fsl-a`, 2 checkpoint) đã chạy xong, chưa phân tích, chưa commit kết quả | Dừng ở đây |
| Đăng ký, xác thực 1:1, định danh 1:N trong demo | không ai | Đã push trước bản 2 (`seminar2/demo/verify.py`, `README_VERIFY.md`, test) | Hòa quyết định giữ hay bỏ |
| Khung báo cáo đồ án | H4 (Hòa) | Đã push trước bản 2 (`final/report/`, 25 trang, số liệu còn `\pending`) | Hòa dùng hoặc bỏ |
| Đề xuất cải tiến miền giả | H3 (Hòa) | Đề xuất, mã, test, smoke 200 bước (`bonus/pseudo_domain/`) | Chỉ là đầu vào cho H3, không chạy dài nếu Hòa không chọn |
| Chi phí mô hình, smoke tái lập | không ai | `analysis/model_cost.py`, `seminar2/repro/` | Đã push trước bản 2 |
