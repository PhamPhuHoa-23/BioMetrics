# Lane Quý: kết quả Q1-Q5 (22/12/2026)

Mọi số dưới đây do lane này tự chạy lại từ đầu bằng mã trong thư mục này. Lệnh chạy: `RUN.md`. Kết quả cũ của lane khác chỉ dùng để đối chiếu.

## Q1. NUAA: train và test có chung người không?

Script `check_nuaa_overlap.py`, kernel Kaggle CPU `nguyenlamphuquy/bm-quy-q1-nuaa-overlap`. Script chỉ đọc 4 file danh sách của bản Detectedface, không mở ảnh. Kết quả: `q1/nuaa_overlap.json`.

Tên file NUAA có dạng `ID_kính_vịtrí_phiên_sốảnh`. Mã người đọc từ tên thư mục và từ tên file khớp nhau ở cả 12.614 dòng, và mọi file trong danh sách đều có trong archive.

| Mức kiểm | Train | Test | Trùng |
|---|---|---|---|
| người | 9 | 16 | **9** (0001-0009, tức mọi người trong train) |
| người, chỉ ảnh thật | 9 | 9 | 3 (0004, 0006, 0007) |
| người + phiên chụp | 18 | 16 | **0** |
| ảnh (cùng lớp, cùng tên) | 3.491 | 9.123 | **0** |

Train chỉ có phiên chụp 01-02, test chỉ có phiên 03.

**Kết luận:** NUAA tách train và test theo **phiên chụp**, không tách theo người. Mọi người trong train đều xuất hiện lại ở test, nhưng ở phiên chụp khác (khác thời điểm, ánh sáng), và không ảnh nào bị dùng lại. Vì vậy số liệu trên NUAA đo khả năng tổng quát sang phiên chụp mới của **người đã gặp**, chưa đo được với người lạ. Có 7 người chỉ xuất hiện ở test (0010-0016). Muốn tách đánh giá người lạ thì chấm riêng trên 7 người này.

Số người trùng khớp với kết quả cũ (`seminar2/results/nuaa_split_audit_20261220/`, 9/9). Phần mới ở đây là mức phiên chụp và mức ảnh.

## Q2. Mặt nạ DFM che được những tần số nào?

Script `dfm_coverage.py`, chạy trên máy. Script không cần dữ liệu: nó chạy nguyên hàm `generate_disc` của mã gốc và tự kiểm 6 giả định về cách `model/fsl.py` dùng mặt nạ. Kết quả: `q2/dfm_coverage.json`, `q2/dfm_coverage.png`.

- Lưới 16×16 sau `fftshift`, tần số 0 ở ô (8, 8). Có 8 vành hình thoi, vành i gồm các ô có khoảng cách L1 = i tới tâm. Số ô mỗi vành là 4, 8, …, 28, 30. Vành 8 chỉ có 30 ô thay vì 32, vì lưới chạy từ −8 tới 7 nên vành bị cắt mất một phía.
- **142/256 ô** có thể bị che. **114 ô không bao giờ bị che**: 113 ô ngoài cùng (L1 > 8, tần số cao theo đường chéo) và ô tần số 0.
- Mỗi bước huấn luyện, DFM bật với xác suất 0,5, bốc 3 trong 8 vành, rồi mỗi ảnh chỉ bị che **một** vành (vành làm loss tăng nhiều nhất). Xác suất một vành cụ thể được đưa vào danh sách ứng viên ở một bước là 0,5 × 3/8 = **0,1875**.

**Kết luận:** DFM không bao giờ ép mô hình bỏ được đặc trưng ở 113 ô tần số cao theo đường chéo. Nếu đường tắt nằm ở vùng đó, DFM không chặn được nó.

## Q3. Điểm của một ảnh có phụ thuộc các ảnh khác trong batch không?

Script `sim_batch_dependence.py`, kernel Kaggle CPU `nguyenlamphuquy/bm-quy-q3-sim-batch`. Checkpoint NUAA seed 2022, bản cuối (`v2_fsl_final_s2022.bin`, `v2_erm_final_s2022.bin`, khớp SHA-256 với Release). Kết quả: `q3/q3_sim_batch.json`.

Thiết kế:
- **Ảnh chấm:** 100 ảnh test NUAA, gồm 50 thật và 50 giả, bốc với seed 2022.
- **Chấm riêng:** mỗi ảnh trong batch 1.
- **Chấm trong batch 96:** 32 ảnh chấm cùng 64 ảnh đệm lấy từ phần còn lại của tập test. Có 4 kiểu ảnh đệm: trộn, toàn thật, toàn giả, và chỉ gồm các ảnh chấm.
- **Ba nhánh:** FSL gốc; FSL cùng trọng số nhưng SIM chia cho max của từng ảnh, để kiểm nguyên nhân; ResNet-18 làm đối chứng.

| Nhánh | Kiểu ảnh đệm | Lệch lớn nhất | Lệch trung bình | Spearman | AUC (riêng → trong batch) | Đổi quyết định ở ngưỡng 0,5 |
|---|---|---|---|---|---|---|
| FSL gốc | trộn | **0,409** | 0,025 | 0,998 | 0,948 → 0,952 | **2/100** |
| FSL gốc | toàn thật | **0,443** | 0,028 | 0,998 | 0,948 → 0,951 | **2/100** |
| FSL gốc | toàn giả | 0,367 | 0,023 | 0,998 | 0,948 → 0,950 | 1/100 |
| FSL gốc | chỉ ảnh chấm | 0,367 | 0,022 | 0,998 | 0,948 → 0,950 | 1/100 |
| FSL, SIM theo từng ảnh | mọi kiểu | 6e-8 | 3e-9 | 1,000 | 0,948 → 0,948 | 0 |
| ResNet-18 | mọi kiểu | 1e-7 | 8e-9 | 1,000 | 0,969 → 0,969 | 0 |

- **Nguyên nhân đã được xác nhận.** Chỉ đổi dòng `style_resi / style_resi.max()` (`docs/UniDefense/model/fsl.py:256`) sang chia cho max của từng ảnh, giữ nguyên trọng số, thì độ lệch giảm từ 0,44 xuống mức sai số số học (6e-8), ngang ResNet-18.
- **Hướng lệch.** Trong batch, điểm "giả" giảm ở khoảng 9/10 ảnh. Các ảnh lệch nhiều nhất đều là **ảnh giả**: ví dụ một ảnh in được 0,824 khi chấm riêng nhưng 0,416 đến 0,509 trong batch, tức tuỳ ảnh đi cùng mà bị đổi từ "giả" sang "thật" ở ngưỡng 0,5. Ảnh thật lệch tối đa 0,026.
- **Ảnh hưởng tới số liệu tổng.** AUC gộp gần như không đổi (lệch dưới 0,004), nên bảng kết quả theo batch vẫn dùng được. Nhưng quyết định cho từng ảnh thì phụ thuộc batch. Hệ thống thật chấm từng khuôn mặt một (batch 1), không giống cách mô hình được huấn luyện và đánh giá theo batch.
- **Ở ngưỡng EER** (0,0148, lấy từ điểm chấm riêng), số ảnh đổi quyết định của FSL gốc là 5 (trộn), 5 (toàn thật), 4 (toàn giả) và 3 (chỉ ảnh chấm) trên 100. Bản SIM theo từng ảnh và ResNet-18 đều là 0. Các số này tính lại ngày 30/12 từ điểm đã lưu trong JSON, sau khi sửa cách tìm ngưỡng (issue #8). Lượt chạy gốc dùng ngưỡng 0,0187 nên chỉ đếm được 2, 3, 2, 2, và đếm 1 ảnh ở bản SIM theo từng ảnh do một điểm nằm đúng ngưỡng, lệch cỡ 1e-9.

**So với kết quả cũ** (SynthASpoof, checkpoint E1, lệch 0,147, 0/96 đổi quyết định): cùng chiều, nhưng trên NUAA hiệu ứng lớn gấp khoảng 3 lần và đã làm đổi quyết định. Kết quả này cũng là bằng chứng cho hướng "SIM theo từng ảnh" (H3 của lane Minh, Cải tiến 1 trong báo cáo): sửa đúng một dòng là hết phụ thuộc batch mà AUC không đổi.

**Giới hạn:** 1 seed, 1 checkpoint, 100 ảnh, chỉ NUAA (chỉ có tấn công ảnh in).

## Q4. Tài liệu tham khảo

`refs_check.py` (Crossref, arXiv, kiểm URL), kết luận trong `refs_check.md`. 8/12 mục đúng. Cần sửa 4 mục:
- **shao2019:** trang phải là 10015-10023 theo DOI IEEE của chính mục này. Lần sửa ngày 19/12 sang 10023-10031 là sai.
- **ISO/IEC 30107-3:2017:** đã bị thu hồi. Đổi sang bản 2023, kèm URL.
- **iso19795**, **rao2021gfnet:** thêm URL.

`refs.tex` là file dùng chung, nên Hòa sửa.

## Q5. Video demo

Kịch bản theo đúng 6 mục bắt buộc của đề: `script.md`. Có checklist trước và sau khi quay. Việc quay còn chờ: số liệu E3, K3, H3 vào báo cáo; chốt commit nộp bài; giấy đồng ý của thành viên nào xuất hiện mặt trong video.
