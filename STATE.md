# BioMetrics: Seminar 1 (Sinh trắc học, HCMUS)

## Now (2026-11-10)
Báo cáo Seminar 1 hoàn chỉnh: `template/main.tex` (kaobook, khổ B4), nội dung chính đúng 10 trang (giới hạn 8 đến 10).
File nộp: `submission/NhomXX_..._Seminar1.pdf` (build lại 2026-11-10 trên nhánh `kiet/seminar1-polish`). Đề bài: `docs/seminar1.txt`.
Số liệu nhóm tự đo (Bảng 5.1) và ghi chú đọc mã nguồn: `analysis/` (chạy lại: `python analysis/fsl_cost.py docs/UniDefense`).

## Build
    cd template && pdflatex main && pdflatex main
Trên TeX Live/TinyTeX cần `\usepackage[english,vietnamese]{babel}` và không nạp `kaotheorems` (đã sửa).

## Manual steps for the user
1. Điền số nhóm: thay `XX` trong `template/main.tex` (3 chỗ), build lại, đổi tên file nộp.
2. Cả nhóm đọc lại các đoạn mới (TC1 mô hình toán, TC4 đối chiếu mã nguồn, TC5 Bảng 5.1 và đề xuất phụ 1) và phụ lục B (khai báo AI); bổ sung công cụ AI khác nếu thành viên nào đã dùng.
3. Ghi rõ phần mỗi người phụ trách trong phụ lục A (hiện cả 5 người cùng một mô tả).
4. Trưởng nhóm nộp lên Moodle, mục Seminar 1.

## Decisions ledger
- 2026-11-10: giữ khổ B4 (không đổi A4); đóng góp chia đều 20%; số nhóm để XX cho nhóm tự điền.
- 2026-11-10: phụ lục B khai báo thêm phần Claude Code hỗ trợ ở phiên cải tiến (bản cũ đã có mục khai báo).
