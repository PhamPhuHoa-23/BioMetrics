# Chạy tái lập giao thức OCIM (bài báo FSL) trên Kaggle: hướng dẫn cho từng bạn

Thầy yêu cầu chạy đủ số cho tái lập bài báo và các baseline. Mỗi bạn chạy **một seed** trên tài khoản Kaggle và quota GPU của **chính mình**
(không dùng tài khoản của người khác). Seed 2023 gồm 12 lượt huấn luyện (3 mô hình × 4 bộ đích, khoảng 3-4 giờ); seed 2024 gồm 8 lượt (2 mô hình × 4 bộ đích, khoảng 2-3 giờ) trên GPU Kaggle.

Giao thức: học trên 3 trong 4 bộ {MSU, CASIA, OULU, NUAA}, thử trên bộ còn lại (giống OCIM của bài báo; NUAA thay Replay-Attack vì chưa có bộ này).
Mô hình: FSL gốc, baseline ResNet-18 (FSL bỏ phần tần số), và FSL tắt DFM (chỉ seed 2023). Mỗi nguồn giữ lại 15% video làm tập val để chọn ngưỡng, **không** dùng miền đích để chọn ngưỡng. Quy tắc kết luận đã đăng ký trước trong `seminar2/lanes/hoa/PREREG_ocim4.md`.

## Phân công
- Nguyên: seed 2023 (thư mục `seed2023`)
- Kiệt: seed 2024 (thư mục `seed2024`)
- Phú Hòa chạy seed 2022 trên máy mình.

## Việc cần làm (mỗi bạn, ~10 phút thao tác)
1. Nhờ Phú Hòa chia sẻ (cộng tác viên) hai dataset PRIVATE trên Kaggle cho tài khoản của bạn: `haphmph/bio-ext-faces-private` (ảnh mặt đã cắt), `haphmph/bio-ext2-faces-private` (thêm LCC-FASD, CelebA-Spoof, ROSE-Youtu) và `haphmph/bio-siw-pilot-private` (trọng số ResNet-18). Dữ liệu chỉ dùng nội bộ nhóm, **không chia sẻ ra ngoài** (điều khoản bộ dữ liệu cấm phân phối lại).
2. Mở `kernel-metadata.json` trong thư mục của bạn, thay `USERNAME` bằng username Kaggle của bạn (cả trong `"id"`).
3. **Chạy thử trước**: copy `kernel-metadata.json` + `kernel.py` từ thư mục `smoke` (cũng thay `USERNAME`), chạy
   `kaggle kernels push -p <thư mục smoke>`. Smoke chỉ chạy 30 bước, 1 lượt (khoảng 10 phút). Nếu `DONE` và có file `ocim4_scores_*.zip` trong Output thì tiếp bước 4.
4. Chạy thật: `kaggle kernels push -p seed2023` (hoặc `seed2024`). Kiểm tra `kaggle kernels status <username>/<slug>`; chọn GPU trong Settings của kernel nếu Kaggle không tự cấp (T4 hoặc P100 đều được).
5. Xong thì tải Output (`ocim4_scores_<seed>.zip`, nhỏ) gửi lại cho Phú Hòa. Chỉ gửi file điểm, không gửi ảnh mặt.
Kernel ghi điểm từng lượt trong lúc chạy và nén vào file zip ở cuối. Nếu phiên bị ngắt giữa chừng, báo lại cho Phú Hòa để chia nhỏ phần còn lại.

Lưu ý: dùng đúng quota của mình, một kernel một lúc, không chạy trùng seed.
