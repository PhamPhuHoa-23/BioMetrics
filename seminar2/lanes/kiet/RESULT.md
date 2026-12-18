# Kết quả lane Kiệt (cập nhật 17/12/2026)

**K1. Kiểm thử tự động: xong.** Trên máy Kaggle CPU sạch (cài đúng `requirements.txt`, submodule `docs/UniDefense` ở `6213c4e`), bốn bộ test chính cùng test hậu kiểm đạt 51/51, test công tắc cắt bỏ đạt 6/6, không bài nào bỏ qua; các test khớp với mã tác giả chạy thật (`tests/README.md`). Một lỗi ở bản kernel đầu là lỗi của chính test (khai sai số kênh SIM 256 thay vì 512), đã sửa trong tệp test.

**K2. Bản vá và smoke: xong 5/6 cấu hình.** `patches/ablation_switches.py` thêm hai công tắc vào mã gốc: tắt DFM (vẫn tung đồng xu như cũ để dãy ngẫu nhiên không lệch, nhưng không che) và tắt SIM (trả nguyên F', vẫn giữ bộ giải mã và mất mát tái tạo). Khi tắt cả hai công tắc, đầu ra trùng mã chưa vá (đã test). Smoke 200 bước chạy xong cho full, nolf, notri, nodfm, nosim; thời gian ở `MSG_HOA.md`. Cấu hình thứ 6 chờ Hòa chọn ở H3.

**K3. Cắt bỏ đủ 3 seed: chưa chạy, chờ Hòa gật đầu.** Đăng ký trước ở `ablation/PREREG.md`. Điều quan trọng rút từ smoke: AUC test trong miền SynthASpoof đã bằng 1,0 sau 200 bước ở mọi cấu hình, nên chỉ số chính đổi sang AUC gộp khác bộ (Unidata/Axon), ghi trong mục Amendment trước khi có kết quả.

**Kiểm thiết kế K3 (18/12).** Với 3 seed chỉ thấy được chênh AUC chéo miền từ khoảng 0,14; quy tắc bootstrap hai tầng báo khác biệt giả 29 % trên tập cỡ NUAA (mô phỏng). PREREG đã thêm Amendment 18/12 (cả bootstrap và khoảng t theo seed phải cùng loại 0). Chi tiết và ba lựa chọn số seed cho Hòa: `ablation/DESIGN_CHECK.md`.

**K4. Kiểm số trong báo cáo Seminar 2: xong.** `number_audit.md` dò từng con số trong `seminar2/report/main.tex` với tệp và dòng nguồn. Không số nào sai giá trị. Một câu đã sửa chữ (lần chạy 2 bước là trên tệp ZIP giả lập của test, không phải dữ liệu thật). Còn 2 số chưa có nguồn trong kho: số người của bốn bộ OCIM (cần trích bài gốc, việc của Q4) và "16 GB VRAM" (thông số T4, giữ hoặc bỏ). Bảng cắt bỏ có khoảng tin cậy sẽ thêm vào tệp này khi K3 xong.

**Phần thêm (điểm cộng), chi tiết ở `README.md`:**
- Chi phí đo trên CPU laptop, lô 1 ảnh: FSL gốc 12,02M tham số, 6,42 GFLOPs, 76,1 ms; bỏ khối giải mã 2-3 khi suy luận 5,35 GFLOPs, 62,2 ms (logit không đổi); bản cải tiến gọn 7,87M, 4,81 GFLOPs, 53,1 ms; ResNet-18 48,2 ms. So khớp 1:N với 100.000 template mất 15,7 ms.
- Đề xuất cải tiến `bonus/pseudo_domain/PROPOSAL.md`: bộ ba bất đối xứng theo miền giả (thiết bị chụp), không đổi chi phí suy luận; mã và test xong, smoke chạy được; chỉ là đầu vào cho H3, chưa có kết quả.
- Nghiên cứu hậu kiểm trên checkpoint NUAA (hiệu chỉnh ngưỡng theo ảnh đăng ký, AdaBN, điểm một lớp): đã đăng ký trước, đang chạy trên Kaggle CPU, chưa có kết quả.
