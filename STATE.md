# BioMetrics: Seminar 1 (Sinh trắc học, HCMUS)

## Now (2026-11-10)
Báo cáo Seminar 1 hoàn chỉnh: `template/main.tex` (kaobook, khổ B4), nội dung chính đúng 10 trang (giới hạn 8 đến 10).
File nộp: `submission/NhomXX_..._Seminar1.pdf`. Đề bài: `docs/seminar1.txt`.

## Build
    cd template && pdflatex main && pdflatex main
Trên TeX Live/TinyTeX cần `\usepackage[english,vietnamese]{babel}` và không nạp `kaotheorems` (đã sửa).

## Manual steps for the user
1. Điền số nhóm: thay `XX` trong `template/main.tex` (3 chỗ), build lại, đổi tên file nộp.
2. Cả nhóm đọc lại chương 5 (TC5) và phụ lục B (khai báo AI); bổ sung công cụ AI khác nếu thành viên nào đã dùng.
3. Trưởng nhóm nộp lên Moodle, mục Seminar 1.

## Decisions ledger
- 2026-11-10: giữ khổ B4 (không đổi A4); đóng góp chia đều 20%; số nhóm để XX cho nhóm tự điền.
- 2026-11-10: chấm giả lập theo rubric 2 vòng: 7,4 lên khoảng 8,6 trước các sửa vòng 2. Đã sửa: cầu nối Li 2004 (chương 20 tr. 413 và bài báo cùng trích), công thức điểm số MSI, hạn chế lấy từ phụ lục bài báo, TC5 có giả thuyết, cách đo, baseline, rủi ro; tham khảo theo thứ tự IEEE.

## Còn mở (chỉ nhóm làm được)
- Bảng phân công: ghi cụ thể ai phụ trách chương nào (vấn đáp hỏi theo phần mình phụ trách).
- Hình quy trình MSI trong core-technique.tex đang tắt (\iffalse) vì bật lên sẽ quá 10 trang.
