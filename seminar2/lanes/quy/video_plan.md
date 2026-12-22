# Kế hoạch quay video demo đồ án (Quý, 22/12/2026)

Kịch bản từng cảnh và lời thuyết minh: `script.md`. File này nói **quay bằng cách nào, khi nào, cần gì, và còn gì phải chốt**.

## 1. Yêu cầu của đề (mục 4, `docs/final_project.txt`)

| Yêu cầu | Cách đáp ứng trong kế hoạch này |
|---|---|
| 5-10 phút, 6 mục bắt buộc | Tổng 9:30, mỗi cảnh trong `script.md` ghi mục của đề |
| Video là bằng chứng nhóm tự chạy được mã nguồn | Mọi lệnh được gõ và chạy thật trong terminal, quay trực tiếp; không dựng terminal giả, không dán log có sẵn |
| Huấn luyện dài được tua nhanh, ghi rõ thời gian đã bỏ qua | Lúc dựng, `ffmpeg` tăng tốc đoạn huấn luyện và chèn dòng chữ "Đã tua nhanh X phút Y giây". X lấy từ đồng hồ thật của lượt chạy |
| Quay đúng commit nộp bài, hiện mã commit ở đầu | Cảnh đầu chạy `git log -1` trên bản clone ở đúng commit nộp |
| Tối thiểu 1080p, chữ đọc được | Trình duyệt 1920×1080, chữ terminal 20 px |
| Thuyết minh tiếng Việt (tự thu hoặc AI Voice), khuyến khích phụ đề | Mặc định dùng giọng `Linh` (vi_VN) của macOS, kèm phụ đề tạo từ chính lời thuyết minh |
| Chỉ dùng mẫu sinh trắc mà giấy phép cho phép; video chỉ gửi giảng viên và TA | Chỉ dùng ảnh NUAA; bật chế độ làm mờ khuôn mặt có sẵn trong demo (điểm số vẫn hiện); link Drive chỉ chia sẻ cho giảng viên và TA |

## 2. Cách quay

Playwright chỉ ghi được nội dung **bên trong trình duyệt**, không ghi được cửa sổ Terminal của macOS và không ghi âm thanh. Vì vậy:

- **Terminal chạy trong trình duyệt** bằng `ttyd`, một web terminal. Playwright gõ từng lệnh vào đó, lệnh chạy thật, và màn hình được ghi lại. Đây vẫn là terminal thật, chỉ là hiển thị trên trình duyệt.
- **Toàn bộ phần quay chạy trong một kernel Kaggle** (GPU T4, internet bật), không chạy trên máy cá nhân. Theo quy ước của nhóm, mọi thứ nạp dữ liệu hoặc mô hình đều chạy trên Kaggle. Kernel gồm 4 việc:
  1. Clone repo từ `git bundle` ở commit nộp bài. Repo đang private nên bundle được đưa lên dataset Kaggle riêng tư. Bundle chỉ chứa mã, không có dữ liệu hay khóa.
  2. Bật `ttyd` và LiveCheck (`seminar2/demo/run_demo.py`) trên localhost.
  3. Chạy Chromium headless (Playwright) ở 1920×1080, `record_video_dir`, mở lần lượt các cảnh theo `script.md`.
  4. Xuất `raw_*.webm` của từng cảnh, kèm `timeline.json` ghi mốc bắt đầu và kết thúc của mỗi lệnh.
- **Phần dựng làm trên máy cá nhân**, không cần dữ liệu hay mô hình:
  - `say -v Linh` đọc lời thuyết minh của từng cảnh, ra file `.aiff`.
  - `ffmpeg` ghép video và tiếng, tăng tốc đoạn huấn luyện kèm dòng chữ thời gian đã bỏ qua, gắn phụ đề, xuất MP4 H.264 1080p 30 fps.
- **Nhịp quay theo tiếng.** Tạo tiếng thuyết minh trước để biết độ dài từng cảnh. Playwright chờ đúng chừng đó giây ở mỗi cảnh, nên khi dựng không phải cắt hay kéo giãn hình.

Các file sẽ viết, đều trong `seminar2/lanes/quy/video/`:

| File | Việc |
|---|---|
| `narration.md` | Lời thuyết minh theo cảnh, lấy từ `script.md` |
| `make_audio.sh` | `say` từng cảnh, đo độ dài, xuất `durations.json` và `subs.srt` |
| `record.py` | Kịch bản Playwright cho từng cảnh |
| `build_record_kernel.py` | Đóng gói kernel Kaggle (bundle, ảnh mẫu đã chọn, `record.py`, `durations.json`) |
| `pick_samples.py` | Kernel CPU chọn trước ảnh cho mục 5 (xem mục 4 dưới) |
| `assemble.sh` | `ffmpeg` ghép thành `video_final.mp4` |

## 3. Mục 3: chạy thực nghiệm nào trước ống kính

Đề yêu cầu quay lệnh chạy và log thật. Có hai lựa chọn:

| Lựa chọn | Ưu | Nhược |
|---|---|---|
| **A. Một lượt NUAA FSL, seed 2022, trên T4** (đề xuất) | Dữ liệu tải được ngay bằng Drive ID đã có. Khớp một dòng trong bảng NUAA của báo cáo. Dòng `Eval Step` cuối của lượt chạy được đặt cạnh bảng NUAA trong báo cáo. ROC/DET ở mục 4 do `recompute_from_release.py` xuất từ điểm đã lưu; muốn có ROC của chính lượt vừa chạy thì cần viết thêm `score_run.py` | Không phải thí nghiệm SynthASpoof (E1). Khoảng 30 phút GPU |
| B. Một lượt E1 (`fsl_official`, seed 2022) trên SynthASpoof | Đúng thí nghiệm chính của báo cáo | Tài khoản `nguyenlamphuquy` chưa có quyền đọc `SynthASpoof.zip` (đang ở tài khoản `chinguyeen` và `vkhoinguyen`), nên phải xin chia sẻ trước. Khoảng 40 phút GPU |

Với cả hai lựa chọn, kết quả chỉ được so **gần đúng** với số trong báo cáo, vì chạy lại trên GPU không ra từng bit giống nhau. Thuyết minh phải nói rõ điều này, không nói "khớp tuyệt đối".

## 4. Mục 5: chọn trước mẫu cho đăng ký và xác thực

Đề bắt buộc có ít nhất **một cặp genuine, một cặp impostor và một lần hệ thống quyết định sai**, kèm giải thích. Không thể chờ may mắn gặp lỗi trước ống kính, nên `pick_samples.py` chạy trước trên Kaggle CPU:

1. Lấy ảnh thật của 3 người trong NUAA có ở cả train và test (0004, 0006, 0007; xem Q1). Đăng ký bằng ảnh phiên 01, xác thực bằng ảnh phiên 03.
2. Chấm PAD và cosine cho mọi cặp ứng viên. Chọn:
   - một **cặp genuine** được chấp nhận rõ ràng;
   - một **cặp impostor** bị từ chối rõ ràng;
   - một **quyết định sai**, ưu tiên theo thứ tự: (a) ảnh in của người đã đăng ký mà PAD cho qua và được chấp nhận (tấn công thành công); (b) ảnh thật bị PAD chặn nhầm; (c) cặp genuine bị từ chối vì cosine dưới 0,70.
3. Ghi **tên file** đã chọn ra `samples.json`, không chép ảnh vào repo. Kernel quay đọc đúng các file đó.

Lời giải thích cho trường hợp sai lấy từ số thật của lần chọn, không viết sẵn.

## 5. Lịch làm

| Mốc | Việc | Ai |
|---|---|---|
| 23-24/12 | Chốt 5 quyết định ở mục 7 | Quý (hỏi nhóm nếu cần) |
| 24-26/12 | Viết các file ở mục 2; chạy `pick_samples.py`; quay **bản nháp** trên commit hiện tại | Claude Code, Quý duyệt |
| 26-27/12 | Xem bản nháp: tốc độ đọc, chữ, nhịp, chỗ nói sai. Sửa `narration.md` hoặc `record.py` | Quý |
| Khi có số E3, K3, H3 trong báo cáo | Cập nhật lời thuyết minh mục 4 và 6 | Quý |
| Sau khi Hòa chốt commit nộp, trước 13/01/2027 | Quay **bản cuối**: đúng commit nộp, một lượt kernel khoảng 1 giờ, dựng khoảng 10 phút | Quý |
| Trước 15/01/2027 23:59 | Xem lại theo checklist ở mục 8; tải lên Drive; chia sẻ cho giảng viên và TA; ghi `url.txt` | Quý |

Quay lại bản cuối chỉ là chạy lại kernel và `assemble.sh`, nên đổi commit hay đổi lời thuyết minh không tốn nhiều công.

## 6. Rủi ro và cách xử lý

| Rủi ro | Cách xử lý |
|---|---|
| Hết hoặc thiếu quota GPU của `nguyenlamphuquy` | Kiểm quota trên trang Kaggle trước khi quay bản cuối. Bản nháp dùng lượt huấn luyện ngắn (vài trăm bước) để tiết kiệm quota |
| Chromium trên Kaggle thiếu font tiếng Việt, chữ vỡ | Cài `fonts-noto-core`. Bản nháp sẽ lộ lỗi này |
| `ttyd` không cài được qua `apt` | Tải bản static từ GitHub release của ttyd |
| LiveCheck chưa sẵn sàng khi Playwright mở trang | Chờ `/api/gallery` trả 200 rồi mới quay |
| Lượt huấn luyện lỗi giữa chừng | `record.py` dừng và ghi lỗi; không dựng video từ lượt lỗi |
| Giọng `Linh` nghe máy, đọc sai từ chuyên môn (AUC, HTER, FSL) | Viết lời thuyết minh theo cách đọc (ví dụ "ây-iu-xi"); nếu vẫn kém thì Quý tự thu âm theo đúng `narration.md` (mục 7, câu 3) |
| Video lộ thông tin bí mật (Drive ID, token) | Kernel không bao giờ in ID; bundle chỉ có mã; trước khi tải lên, tìm chuỗi ID trong log và xem lại toàn bộ video |

## 7. Cần Quý chốt trước khi bắt tay làm

1. **Mục 3 chạy lượt nào:** A (NUAA, làm được ngay) hay B (E1 SynthASpoof, cần xin quyền đọc dữ liệu)?
2. **Làm mờ khuôn mặt** ở mục 5: bật (an toàn với điều khoản NUAA "không phát tán dữ liệu", điểm số vẫn hiện) hay tắt (dễ thấy genuine và impostor hơn)? Nên hỏi cả nhóm.
3. **Giọng thuyết minh:** AI `Linh` hay Quý tự thu? Tự thu thì dễ nghe hơn và giúp lúc vấn đáp, nhưng tốn khoảng 1 giờ.
4. **Dùng tài khoản Kaggle `nguyenlamphuquy`** cho kernel quay, kể cả khoảng 1 giờ GPU cho bản cuối?
5. **Khai báo AI:** video được dựng bằng công cụ AI (Playwright do Claude Code viết, giọng AI nếu chọn). Cần một dòng trong phụ lục A.2 của báo cáo (Hòa sửa).

## 8. Checklist trước khi nộp

- [ ] Mã commit ở cảnh đầu trùng commit cuối trên GitHub trước hạn và trùng `url.txt`.
- [ ] Đủ 6 mục, tổng 5-10 phút.
- [ ] Mọi đoạn tua nhanh có dòng chữ ghi thời gian đã bỏ qua.
- [ ] Số trên màn hình mục 4 khớp báo cáo (hoặc lời thuyết minh nói rõ chỗ lệch và vì sao).
- [ ] Mục 5 có genuine, impostor và một quyết định sai kèm giải thích.
- [ ] Không thấy Drive ID, token, đường dẫn Drive hay email trong video.
- [ ] Ảnh mặt chỉ từ NUAA (hoặc thành viên có giấy đồng ý).
- [ ] Phụ đề khớp lời đọc.
- [ ] Link Drive chỉ chia sẻ cho giảng viên và TA, không công khai.
