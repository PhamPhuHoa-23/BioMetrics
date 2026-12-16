# Báo cáo Seminar 2 (LaTeX, template Kaobook B4)

Báo cáo tuân theo đề Seminar 2 môn Sinh trắc học (CSC14112, hạn nộp **31/12/2026 23:59**):
- Cùng template `kaobook` B4 10pt và tiếng Việt như Seminar 1.
- Độ dài nội dung chính: **4-6 trang** (không tính trang bìa, tài liệu tham khảo IEEE và phụ lục).
- Tên tệp PDF khi nộp Moodle (chỉ trưởng nhóm nộp): `Nhom01_23122030_23122039_23122041_23122044_23122048_Seminar2.pdf`.

## Cách biên dịch

```bash
cd seminar2/report
pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

Chạy đủ 3 lượt để ổn định số trang và tham chiếu chéo. Không commit các tệp trung gian (`.aux`, `.log`, `.out`, `.toc`).

## Việc cần hoàn thiện trước 31/12/2026

1. Trưởng nhóm (Phạm Phú Hòa) kiểm tra hộp bình luận chấm điểm Seminar 1 trên Moodle và cập nhật nguyên văn góp ý của TA vào Bảng phản hồi ở Mục 1.5 (`main.tex`).
2. Kiểm tra lại bảng phân công ở Phụ lục A khớp với lịch sử commit thực tế của cả 5 thành viên trước khi xuất PDF nộp.
