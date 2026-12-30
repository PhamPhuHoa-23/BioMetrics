# Góp ý báo cáo Seminar 2, phần của Minh (chương 2 và mục 3.1), issue #18

Mình đối chiếu `main.tex` với mã trong `docs/UniDefense` và kết quả trong `seminar2/lanes/`.

## Cần sửa

**1. Mục 3.1, Hạn chế 4: số liệu đã cũ và đang nói nhẹ hơn thực tế.**
Đoạn này ghi độ lệch lớn nhất 0,147 và "chưa ảnh nào bị đổi từ thật sang giả hay ngược lại". Đó là kết quả cũ trên SynthASpoof. Phần Q3 của Quý (`seminar2/lanes/quy/RESULT.md`) đo trên NUAA: độ lệch lớn nhất 0,443, có 2/100 ảnh đổi quyết định ở ngưỡng 0,5, còn AUC gộp gần như không đổi (lệch dưới 0,004).

Câu đề nghị thay hai câu cuối của đoạn:

> Trên SynthASpoof (96 ảnh), xác suất của cùng một ảnh lệch nhau nhiều nhất 0,147 và chưa ảnh nào đổi quyết định. Trên NUAA (100 ảnh, một seed), độ lệch lớn nhất là 0,443 và có 2 ảnh đổi quyết định ở ngưỡng 0,5, dù AUC trên cả tập gần như không đổi. Khi SIM chia cho giá trị lớn nhất của từng ảnh và giữ nguyên trọng số, độ lệch chỉ còn ở mức sai số làm tròn.

**2. Mục 2.2, đoạn về DFM: thiếu BatchNorm.**
Báo cáo ghi trong lúc che thử, mã "cũng tắt Dropout". Mã gọi `self.eval()` (`model/fsl.py`, dòng 212), nên ngoài tắt Dropout còn chuyển BatchNorm sang dùng thống kê đã lưu.

Đề nghị: "Trong lúc che thử, mã chuyển mô hình sang chế độ đánh giá: tắt Dropout và cho BatchNorm dùng thống kê đã lưu."

**3. Mục 3.1, Hướng cải tiến: tiêu chí đạt đang gộp hai thay đổi.**
Thay `ResBlock2` không làm mất phụ thuộc theo batch, chỉ sửa SIM mới làm được, và phần này Quý đã kiểm với trọng số cũ. Nên ghi rõ: sửa SIM được đánh giá bằng độ phụ thuộc theo batch, khối Fourier được đánh giá bằng AUC và số tham số. Ngưỡng "AUC giảm không quá 0,01" cần ghi số seed, vì với một seed thì chênh 0,01 có thể chỉ là nhiễu.

## Đã kiểm và khớp mã

- Bảng 2.1: cả tám dòng khớp mã và cấu hình (cắt ngẫu nhiên và lật khi huấn luyện, chỉ đổi kích thước và chuẩn hoá khi kiểm thử, hệ số bộ ba 0,1, lớp thật là cột 0, điểm lấy trung bình theo video).
- Số dải DFM che thử trong mã là 3 (`mc_steps: 3`), DFM chạy ở khoảng một nửa số bước.
- SIM lấy giá trị lớn nhất trên cả batch (dòng 256).
- Mô hình tốt nhất được chọn theo kết quả trên bộ đích.
- `ResBlock2` khoảng 4,7 triệu tham số; khối đề xuất 0,57 triệu khớp ghi chú trong `seminar2/models/fsl_core.py`.
- Câu "phụ lục của bài ghi bốn dải tần": đúng, mục 1 của phụ lục đặt số mặt nạ được chọn K = 4.
