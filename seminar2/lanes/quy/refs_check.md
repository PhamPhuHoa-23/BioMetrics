# Q4. Kiểm `seminar2/report/refs.tex` (Quý, 22/12/2026)

Cách kiểm: `python seminar2/lanes/quy/refs_check.py` so mỗi mục có DOI với bản ghi Crossref (tên bài, tác giả đầu, năm, trang), mục arXiv với arXiv API, mục có URL thì mở URL. Kết quả máy: `refs_check.json`. Ba trang ISO chặn script (Cloudflare 403), nên mở bằng trình duyệt ngày 22/12/2026 và ghi lại số hiệu, tên, tình trạng.

Theo TASKS.md quy tắc 3, `refs.tex` là file dùng chung do Hòa sửa. Bảng dưới là đề nghị, chưa sửa vào `refs.tex`.

| Khóa | Kết luận | Đề nghị sửa | Nguồn đối chiếu |
|---|---|---|---|
| nixon2008 | đúng | không | Crossref 10.1007/978-0-387-71041-9_20: cùng tên chương, tác giả đầu Nixon, trang 403-423. Crossref không ghi năm, sách ghi 2008 |
| cao2025 | đúng | không | Crossref 10.1109/WACV61041.2025.00107: trang 1005-1015 |
| cao2025supp | đúng | không | URL trả 200 |
| unidefense | đúng | không | URL trả 200. Commit 6213c4e có trong submodule `docs/UniDefense` (ngày commit 2025-11-04) |
| **shao2019** | **sai trang** | đổi `pp. 10023--10031` thành **`pp. 10015--10023`** | Crossref của chính DOI trong mục (10.1109/CVPR.2019.01026, bản IEEE) ghi 10015-10023. Trang CVF Open Access không ghi trang trong BibTeX. Mục này trích DOI của IEEE nên trang phải theo IEEE, giống các mục cao2025, he2016, fang2023 (đều khớp Crossref). Lần sửa ngày 19/12 sang 10023-10031 làm mục lệch khỏi DOI của nó |
| he2016 | đúng | không | Crossref 10.1109/CVPR.2016.90: trang 770-778 |
| **iso30107** | **bản đã thu hồi**, thiếu URL | đổi sang bản hiện hành: *Information Technology---Biometric Presentation Attack Detection---Part 3: Testing and Reporting*, ISO/IEC Standard 30107-3:2023, 2023. [Online]. Available: \url{https://www.iso.org/standard/79520.html} | iso.org/standard/67381: bản 2017 "Withdrawn", "New version available: ISO/IEC 30107-3:2023". iso.org/standard/79520: bản 2023, Edition 2, công bố 2023-01, đang hiệu lực. Nếu nhóm cố ý dùng định nghĩa của bản 2017 thì giữ 2017 nhưng thêm URL https://www.iso.org/standard/67381.html và ghi rõ là bản đã thu hồi |
| **iso19795** | đúng, thiếu URL | thêm `[Online]. Available: \url{https://www.iso.org/standard/73515.html}` | iso.org/standard/73515: ISO/IEC 19795-1:2021, Edition 2, công bố 2021-05 (bản sửa lỗi 2024-09), đang hiệu lực |
| tan2010 | đúng | không | Crossref 10.1007/978-3-642-15567-3_37: trang 504-517 |
| fang2023synthaspoof | đúng | không | Crossref 10.1109/CVPRW59228.2023.00113: trang 1061-1070 |
| li2021fno | đúng | không | arXiv 2010.08895: cùng tên bài, tác giả đầu Li |
| **rao2021gfnet** | đúng, thiếu URL | thêm `[Online]. Available: \url{https://proceedings.neurips.cc/paper/2021/hash/07e87c2f4fc7f7c96116d8e2a92790f5-Abstract.html}` | Trang NeurIPS trả 200; BibTeX của NeurIPS: tập 34, trang 980-993, khớp mục |

Tóm tắt: 8/12 mục đúng nguyên trạng. Cần sửa 4 mục: trang của shao2019, phiên bản ISO 30107-3, và thêm URL cho iso19795, rao2021gfnet. Sau khi sửa, mọi mục đều có DOI hoặc URL.
