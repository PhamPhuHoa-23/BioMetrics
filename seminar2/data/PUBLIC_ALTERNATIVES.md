# Dữ liệu công khai thay thế (tra ngày 2026-11-11)

Chỉ tính bộ tải được **từ nguồn chính thức, không cần ký**. Bản do cá nhân đăng lại trên Kaggle (ví dụ `immada/casia-fasd`, `minhtranv/msu-mfsd-...`, `mizaku/oulu-npu-test`) **không dùng**: giấy phép gốc cấm phát tán lại, và nhóm không giải thích được nguồn khi bị hỏi.

## Mở hoàn toàn

| Bộ | Trang chính thức | Điều khoản | Quy mô, loại tấn công | Dùng trong gói này |
|---|---|---|---|---|
| **NUAA Photograph Imposter** | trang tải của NUAA (Tan et al., ECCV 2010) | Chỉ nghiên cứu, phi thương mại; **không chia sẻ lại link** (vì vậy link không nằm trong repo, chỉ trong file cục bộ `seminar2/data/.nuaa_drive_id`, đã gitignore) | 15 người; 5.105 ảnh thật, 7.509 ảnh giả; chỉ tấn công ảnh in; có danh sách train/test chính thức | **Đang chạy:** `kaggle/nuaa_main.py`, FSL so với ResNet-18, 3 seed |
| **CelebA-Spoof** | https://github.com/ZhangYuanhan-AI/CelebA-Spoof | Chỉ nghiên cứu, phi thương mại; không phát tán lại (được sao chép nội bộ một nơi) | 625.537 ảnh, 10.177 người; in, phát lại, mặt nạ; khoảng 77 GB chia 50 phần | Chưa dùng: quá lớn cho một kernel Kaggle, và tải lại lên Kaggle thành dataset dùng chung là vi phạm điều khoản |

## Cần form hoặc thỏa thuận (cùng cách xin như OCIM)

Rose-Youtu (form và thỏa thuận), SiW / SiW-Mv2 (thỏa thuận MSU), CASIA-SURF / CeFA, WMCA, Replay-Mobile, 3DMAD (Idiap, EULA). LCC-FASD, Zalo AI 2022, MSU-USSA, WFAS: không tìm được nguồn chính thức công khai.

## Không dùng nếu chưa hỏi giảng viên

**UniAttack** (link OneDrive có mật khẩu trong README của mã gốc UniDefense): tác giả bài báo phát hành, nhưng được làm từ OULU-NPU, HQ-WMCA, SiW-Mv2, tức các bộ cần ký thỏa thuận. Dùng có thể vi phạm EULA của các bộ gốc; chỉ dùng khi giảng viên đồng ý.

## Hệ quả cho Seminar 2

- NUAA cho **kết quả đầu tiên trên mặt người thật** và một checkpoint cho demo, hoàn toàn bằng dữ liệu mở. Đây **không phải** tái lập Bảng 1: NUAA chỉ có ảnh in và tập train, test cùng một bộ, nên kiểm được "phương pháp chạy và học được", không kiểm được khả năng tổng quát hóa sang miền mới.
- Tái lập Bảng 1 vẫn cần 4 bộ OCIM (thư trong `emails/`).
- Nếu muốn một phép thử khác miền chỉ bằng dữ liệu mở: huấn luyện trên một phần CelebA-Spoof, thử trên NUAA. Việc này cần tải CelebA-Spoof theo từng phần ngay trong kernel, khá tốn công; chưa làm.
