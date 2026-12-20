# Q4. Kiểm `seminar2/report/refs.tex` (tra ngày 2026-12-19, trang nguồn chính thức khi mở được)

| Khóa | Kết luận | Ghi chú và nguồn |
|---|---|---|
| nixon2008 | đúng | DOI 10.1007/978-0-387-71041-9_20, trang 403-423 (Springer). Nơi xuất bản Springer ghi Boston, MA, tệp ghi New York, NY (không đổi) |
| cao2025 | đúng | WACV 2025, trang 1005-1015, PDF: openaccess.thecvf.com (bài Cao_Towards_Generalized_Face_Anti-Spoofing_from_a_Frequency_Shortcut_View). DOI 10.1109/WACV61041.2025.00107 chỉ thấy trong danh mục trích dẫn của bài khác, chưa mở được trang IEEE |
| cao2025supp | chưa xác nhận | Không mở được URL phụ lục (CVF trả 403). Mở tay trước khi giữ |
| unidefense | **cần người xác nhận** | Công cụ tra cứu cho rằng kho này gắn với bài IJCV 2024 "Towards Unified Defense for Face Forgery and Spoofing Attacks via Dual Space Reconstruction Learning" (6 tác giả), không phải bài WACV 2025. Chưa đổi `refs.tex` vì không thấy trang nào ghi rõ; đọc README kho tại https://github.com/VISION-SJTU/UniDefense rồi sửa tác giả, năm, tên |
| shao2019 | **đã sửa** | Trang đúng là 10023-10031 (trang CVF), tệp cũ ghi 10015-10023. DOI 10.1109/CVPR.2019.01026 đúng |
| he2016 | đúng | CVPR 2016, trang 770-778, DOI 10.1109/CVPR.2016.90 (IEEE Xplore) |
| iso30107 | cân nhắc | Bản 2017 đã chuyển "Historical" trên ANSI, có bản 2023; chưa xác nhận tên và ngày bản 2023. Giữ 2017 nếu nhóm cố ý dùng bản đó |
| iso19795 | đúng | Bản 2021, không có trang danh mục ISO để dẫn URL |
| tan2010 | đúng | LNCS 6316, trang 504-517, DOI 10.1007/978-3-642-15567-3_37 |
| fang2023synthaspoof | đúng | CVPRW 2023, trang 1061-1070, DOI 10.1109/CVPRW59228.2023.00113 |
| li2021fno | đúng | ICLR 2021, arXiv:2010.08895 |
| rao2021gfnet | đúng | NeurIPS 2021 (Advances in Neural Information Processing Systems 34), trang 980-993; có thể thêm arXiv:2107.00645 |

Còn lại cho người: `unidefense`, `cao2025supp`, quyết định bản ISO 30107-3.

## Cập nhật 2026-12-20 (Claude Code, lane Minh)

- `unidefense`: đúng. Kho `VISION-SJTU/UniDefense` do Junyi Cao (tài khoản XJay18) và nhóm của Chao Ma công bố; commit 6213c4e ngày 04/11/2025 (`git log` trong `docs/UniDefense`). Giữ "J. Cao and C. Ma, 2025". Bài IJCV 2024 (Cao, Zhang, Yao, Ding, Yang, Ma) là một bài khác cùng kho, báo cáo không trích nên không cần thêm.
- `cao2025supp`: đã mở được (URL trong refs trả về PDF 977 KB). Ba chỗ báo cáo cuối trích đều khớp: P = 16 và K = 4 (mục Implementation details), hai hạn chế ở mục 6 Limitations (có thể không tổng quát khi khác biệt thật giả ở miền đích khác hẳn miền nguồn; vẫn dễ bị tấn công đối kháng).
