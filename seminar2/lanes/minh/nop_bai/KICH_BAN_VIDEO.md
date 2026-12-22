# Kịch bản video demo (khoảng 8 phút 30 giây)

Theo sáu mục bắt buộc của đề. Đề cho phép dùng giọng đọc AI: dán các đoạn "Lời" vào công cụ đọc. Quay màn hình 1080p, chữ terminal cỡ 18 trở lên. Đây là bản đề xuất của Minh; người dựng video (Quý) cứ sửa.

## Chuẩn bị trước khi quay

```bash
git checkout main && git pull && git log -1 --format='%H %ad'
python seminar2/demo/run_demo.py --check
```

- Dòng `--check` phải in `verification stage: enabled=...`. Lần đầu máy tải khoảng 107 MB trọng số.
- Quay đúng commit nộp bài. Nếu sửa kho sau khi quay thì phải quay lại đoạn 0:00.
- Ảnh người: chỉ dùng cặp mẫu ghi ở mục 5, lấy từ LFW. Video chỉ chia sẻ cho giảng viên và TA.

## 1. Bài toán và phương pháp (0:00 đến 0:55)

**Màn hình:** terminal hiện mã commit 5 giây, rồi trang bìa và Hình quy trình trong `final/report/main.pdf`.

**Lời:** Nhóm 01 tái lập bài báo của Cao và Ma ở WACV 2025 về chống giả mạo khuôn mặt. Một tấm ảnh in hoặc một đoạn video phát lại có thể đánh lừa hệ thống nhận diện. Bài báo cho rằng mô hình hay học vẹt vài dải tần số, và đề xuất FSL để che bớt các dải đó khi học. Câu hỏi của nhóm là: ý tưởng này còn giúp được gì khi chỉ có một bộ dữ liệu huấn luyện?

## 2. Môi trường và cài đặt (0:55 đến 1:45)

**Màn hình:** `README.md` mục cài đặt, rồi chạy:

```bash
python -c "import torch, platform; print(platform.platform(), torch.__version__)"
pytest -p no:cacheprovider seminar2/eval/test_metrics.py seminar2/models/test_fsl_core.py -q
```

**Lời:** Nhóm chạy mã gốc ở commit 6213c4e, thêm bốn bản vá để mã chạy được. Các bước cài đặt nằm trong README. Bài kiểm thử tự động so bản tự cài đặt với mã gốc: hai bản cho cùng kết quả.

## 3. Thực nghiệm chính (1:45 đến 3:15)

**Màn hình:** `seminar2/lanes/minh/RUN.md`, trang kernel trên Kaggle, rồi log của một lượt chạy: `seminar2/lanes/minh/e2/runs/fsl_official_s2022/train.log`. Chữ trên màn hình phải ghi: "Đã tua nhanh, bỏ qua khoảng ... phút" với thời gian thật đọc từ log.

**Lời:** Lượt huấn luyện chính học 4.000 bước trên SynthASpoof, một bộ mặt tổng hợp, trên GPU T4 của Kaggle. Đoạn này được tua nhanh, thời gian bỏ qua ghi trên màn hình. Mỗi mô hình chạy ba seed. Quy tắc kết luận được ghi lại trước khi có số.

## 4. Kết quả (3:15 đến 5:00)

**Màn hình:** Bảng 5.1 và Hình ROC, DET của Chương 5. Rồi chạy:

```bash
python seminar2/lanes/minh/hter_table.py seminar2/lanes/minh/e2/runs/fsl_*_s20*
```

**Lời:** Trong cùng bộ dữ liệu, cả FSL lẫn ResNet-18 thường đều gần như hoàn hảo, nên không phân biệt được ai hơn. Sang bộ dữ liệu khác, cả hai xếp hạng ngược: AUC khoảng 41 và 43 phần trăm, thấp hơn đoán bừa. Bài báo báo mức lỗi giảm một nửa khi thêm FSL; nhóm không thấy lợi ích đó. Lý do khả dĩ là bài báo học trên ba bộ dữ liệu, còn nhóm chỉ có một.

## 5. Đăng ký rồi xác thực (5:00 đến 7:15)

@@DEMO@@

## 6. Phần mở rộng (7:15 đến 8:30)

**Màn hình:** `seminar2/lanes/minh/c1/TABLE.md`, rồi Bảng hiệu chỉnh sau đăng ký ở Chương 5.

**Lời:** Nhóm làm thêm hai việc. Thứ nhất, nén ảnh JPEG ở mức nhẹ. Ngay lập tức trung bình 82 phần trăm ảnh người thật bị coi là giả. Mô hình đang rất nhạy với dấu vết nén. Thứ hai, dùng vài ảnh của người dùng lúc đăng ký để chỉnh lại ngưỡng. Người thật ít bị chặn nhầm hơn, nhưng kẻ tấn công vẫn lọt. Kết luận của nhóm: một lớp chống giả mạo học trên dữ liệu hẹp không đủ để đứng một mình.

## Nộp video

1. Tải lên Google Drive hoặc OneDrive, chia sẻ quyền xem cho giảng viên và TA, không để công khai.
2. Ghi đường dẫn vào `url.txt` cạnh `Report.pdf`, và vào mục "Video demo" ở phụ lục báo cáo.
