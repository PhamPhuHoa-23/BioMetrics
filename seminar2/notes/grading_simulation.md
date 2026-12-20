# Mô phỏng chấm điểm Seminar 2 và đồ án (tự đánh giá, 2026-12-20)

Đây là bản tự rà theo đề (`docs/seminar2.txt`, `docs/final_project.txt`), do người trong nhóm viết, không phải ý kiến độc lập. Không gán điểm số, vì đề không công bố thang điểm cho từng ô; chỉ ghi đạt, thiếu hay rủi ro kèm bằng chứng. Muốn có phán quyết độc lập thì chạy `goldfish-review` trên PDF và kho, không dùng bản này.

## A. Seminar 2 (hạn 31/12/2026 23:59)

| Yêu cầu của đề | Trạng thái | Bằng chứng hoặc khoảng trống |
|---|---|---|
| Tên file `NhomXX_MSSV_..._Seminar2.pdf`, một file, trưởng nhóm nộp | Chưa tạo | Bước H4 của Hòa; `seminar2/report/main.pdf` là bản build, chưa đổi tên |
| 4 đến 6 trang nội dung (không tính bìa, tài liệu tham khảo, phụ lục) | Đạt sát giới hạn | Build 9 trang: bìa 1, nội dung 6 (trang 2 đến 7), tài liệu tham khảo 1, phụ lục 1. Không thêm chữ vào thân bài nữa, chỉ thay |
| Trang bìa: DOI bài báo, link mã gốc, link kho | Đạt | DOI và hai link có trong bìa |
| Tóm tắt phương pháp tối đa nửa trang | Đạt | Mục 1.1 |
| Phạm vi tái lập và cách thực hiện | Đạt | Cốt lõi, chạy mã gốc; đã sửa theo quyết định của Hòa (số liệu chính trên mã gốc) |
| Bộ dữ liệu: nguồn, giấy phép, số mẫu, không trùng đối tượng, ngưỡng chọn trên tập riêng | Đạt, một ngoại lệ | SynthASpoof chia 70/15/15 theo danh tính, ngưỡng trên dev. NUAA có 9/9 người của tập train xuất hiện ở tập test (Kiệt, `lanes/kiet/HANDOVER.md`), cần nói rõ là hạn chế |
| Độ đo, baseline, môi trường, seed | Đạt | `erm` là baseline, seed 2022 đến 2024, T4 |
| Thay đổi so với bài báo | Đạt, mỏng | Chỉ 2 lần nhắc trong báo cáo; nên có một câu liệt kê: thu nhỏ bước (4.000 so với 8.000), SynthASpoof thay OCIM, ImageNet pretrained |
| Bảng đối chiếu mã–công thức | Đạt | M1 đã kiểm 8 dòng, 2 dòng đã sửa trong `main.tex` |
| Chi tiết cài đặt bài báo không nêu | Đạt | Mục `sec:undisclosed` |
| Ít nhất 2 hạn chế sẽ kiểm chứng và một hướng cải tiến gắn với hạn chế | Đạt về hình thức | Hạn chế 1 (SIM theo lô), 2 (ngưỡng trên tập đích, DFM phủ hẹp). Hướng cải tiến chờ H3 |
| Kịch bản video: mẫu genuine, impostor, trường hợp sai, cách làm mờ | Đạt | Có trong `main.tex`; bản chi tiết `lanes/quy/script.md`; demo có chế độ làm mờ mới |
| Phân công và mốc thời gian theo tuần | Đạt | Bảng tuần có trong báo cáo |
| Rủi ro và phương án dự phòng | Đạt | Mục rủi ro |
| Tài liệu tham khảo IEEE | Đạt | `lanes/quy/refs_check.md`: Shao 2019 đã sửa; `unidefense` đã xác nhận đúng (commit 6213c4e, 04/11/2025); `cao2025supp` đã mở, 3 chỗ trích khớp (20/12) |
| Phụ lục: bảng phân công, tỷ lệ, khai báo AI | Có, một rủi ro lớn | Xem dưới |
| Phản hồi góp ý TA Seminar 1 | **Thiếu** | Dòng 1 của bảng phản hồi để trống; chỉ Hòa lấy được từ Moodle |
| README đủ 7 mục, requirements.txt, không đẩy dữ liệu hay trọng số | Đạt | Đã kiểm ở 16/12; link tải ở `docs/DOWNLOADS.md` |
| Kho: mỗi người commit bằng tài khoản riêng, khớp bảng phân công | **Rủi ro cao** | Số commit: Minh 105, Kiệt 50, Nguyên 17, Hòa 7, Quý 0. Bảng chia 20% đều cho 5 người và ghi nhiệm vụ không khớp lịch sử (ví dụ Nguyên tự cài `fsl_core`, Minh thiết lập NUAA) |
| Không viết lại lịch sử, mời tài khoản TA | Việc thủ công | Chưa thấy ghi nhận đã mời TA |

## B. Đồ án cuối kỳ (hạn 15/01/2027): R1 đến R5, video, mã

| Mục | Trạng thái | Việc cần làm |
|---|---|---|
| R1 đọc hiểu (sơ đồ tự vẽ) | Có khung `final/report/ch1-paper.tex`, `fig-pipeline.tex` | Kiểm sơ đồ khớp M1 |
| R2 điểm mạnh, hạn chế, cải tiến | Hạn chế có; điểm mạnh cần bằng chứng từ kết quả tái lập | Chờ K3 và H2; H3 chọn hướng |
| R3 giao thức | Đạt | Giữ ghi chú hash zip đã đổi (`lanes/minh/PREREG.md`) |
| R4 kết quả cạnh số bài báo, ROC/DET, sai khác tương đối | **Phần yếu nhất** | Số E1 đã điền vào `final/report/numbers.tex`. Bài báo đo OCIM (HTER 7,40), nhóm đo SynthASpoof và chéo miền: không so trực tiếp được. Phải viết rõ là khác giao thức, và dưới 50% AUC chéo miền cần lời giải thích (miền tổng hợp sang thật, định dạng video so với ảnh) |
| R5 trình bày, trích dẫn, phân công, góp ý, khai AI | Còn khoảng trống | Như mục A |
| Video 5 đến 10 phút: chạy lệnh thật với log, ghi khoảng bỏ qua | Chưa quay | Kịch bản có; cần giấy đồng ý nếu mặt thành viên xuất hiện; demo có chế độ làm mờ |
| Mã: tái lập, README | Đạt phần lớn | `seminar2/repro/` smoke CPU 3 phút 23 giây |
| Điểm thưởng (cải tiến, ablation, chéo miền) | K3 đang chạy; chéo miền đã có | Chờ kết quả |

## C. Điểm yếu nên nói với người chấm trước khi họ hỏi
1. Kết quả chính là âm: FSL không hơn ResNet-18 ở mọi chỉ số, AUC chéo miền dưới 50%. Báo cáo nên kể như một phát hiện về giới hạn của huấn luyện thuần tổng hợp, đừng che.
2. Không có OCIM, nên không đối chiếu trực tiếp số của bài báo.
3. NUAA có trùng người giữa train và test (9/9), nên mọi con số NUAA phải ghi kèm hạn chế này.
4. Bảng phân công và lịch sử commit không khớp; đây là rủi ro bị gọi vấn đáp.

## D. Việc chỉ người trong nhóm làm được
Hòa: chép góp ý TA vào bảng phản hồi, đổi tên và nộp PDF, mời tài khoản TA. Quý: commit bằng `NLPQuy`. Cả nhóm: sửa bảng phân công cho khớp lịch sử commit rồi ký; giấy đồng ý nếu mặt thành viên vào video; 22/12 12:40 mang đơn OCIM.
