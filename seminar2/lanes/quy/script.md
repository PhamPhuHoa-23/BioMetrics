# Q5. Kịch bản video demo (5-10 phút, 1080p, thuyết minh tiếng Việt)

Chỉ dùng mẫu công khai đúng giấy phép; mặt người thật chỉ của thành viên đã ký đồng ý bằng văn bản. Mỗi bước có lệnh thật trong repo; chạy thử từng bước trước khi quay.

| Phút | Nội dung nói | Việc làm trên màn hình | Lệnh hoặc tệp |
|---|---|---|---|
| 0:00-0:45 | Bài toán: chống giả mạo khuôn mặt, vì sao cần tổng quát hóa sang miền lạ | Slide một trang: ảnh thật, in, phát lại | `seminar2/report/main.pdf` mục 1 |
| 0:45-2:00 | Ý tưởng của bài gốc (đường tắt tần số, DFM, SIM, mất mát bộ ba) | Mở bảng đối chiếu mã-công thức | `main.tex` Bảng đối chiếu, `lanes/hoa/notes_source.md` |
| 2:00-3:30 | Phần nhóm tự cài đặt, tách khỏi mã gốc | Cây thư mục, chạy bộ test | `python -m pytest seminar2 -q` |
| 3:30-5:30 | Kết quả: trong miền bão hòa, số chính là chéo miền | Bảng AUC/HTER, ROC/DET | `seminar2/lanes/nguyen/figures/`, `eval/metrics.py` |
| 5:30-7:30 | Demo LiveCheck: PAD trước, rồi đăng ký và xác thực 1:1, định danh 1:N | Web demo, một ảnh thật, một ảnh in | `pip install --no-deps facenet-pytorch`; `python seminar2/demo/run_demo.py --check`; `python seminar2/demo/run_demo.py --device auto` (cổng 8000) |
| 7:30-8:30 | Hạn chế thật: ngưỡng cosine 0,70 chưa tinh chỉnh, 9/9 người train NUAA có trong test | Hiện bảng hạn chế | `main.tex` mục hạn chế, `lanes/kiet/HANDOVER.md` |
| 8:30-9:30 | Tái lập: người ngoài chạy được | Chạy smoke CPU không cần dữ liệu (khoảng 3 phút 23 giây theo STATE) | `seminar2/repro/README.md` |
| 9:30-10:00 | Kết và phân công | Bảng phân công khớp lịch sử commit | `main.tex` bảng phân công |

Chưa có: số liệu M3 (6 lượt SynthASpoof) và ablation K3. Khi có, thay bước 3:30-5:30 bằng bảng thật; không quay phần này sớm.
