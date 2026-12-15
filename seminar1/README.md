# Seminar 1: Phân tích phương pháp (Nhóm 01)

Đề tài: Chương 20 *Spoof Detection Schemes* (*Handbook of Biometrics*, Springer 2008) và bài báo J. Cao & C. Ma, *"Towards Generalized Face Anti-Spoofing from a Frequency Shortcut View"* (WACV 2025).

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `submission/` | Bản PDF đã nộp chính thức (`Nhom01_23122030_23122039_23122041_23122044_23122048_Seminar1.pdf`, 16 trang, 10 trang nội dung) |
| `report/` | Mã nguồn LaTeX (kaobook, khổ B4): `main.tex`, `context-body.tex`, `core-technique.tex`, `tc2-method.tex` đến `tc5-recommendations.tex`, và `images/` |
| `notes/` | Ghi chú bối cảnh và khảo sát ban đầu phục vụ báo cáo |

## Biên dịch lại báo cáo

```bash
cd seminar1/report
pdflatex main && pdflatex main && pdflatex main
```

Cần chạy 3 lượt để số trang mục lục, danh sách hình/bảng và tham chiếu chéo ổn định. Đường dẫn tới PDF bài báo gốc trong `tc2-method.tex` trỏ tới `../../docs/Cao_Towards_Generalized_Face_Anti-Spoofing_from_a_Frequency_Shortcut_View_WACV_2025_paper.pdf`.
