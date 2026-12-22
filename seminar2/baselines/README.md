# Chạy lại các phương pháp so sánh: pull về và chạy

```bash
git pull
bash seminar2/handoff_baselines/clone_baselines.sh seminar2/baselines/repos      # tải đúng commit của repo gốc (không đẩy lên GitHub)
pip install -r requirements.txt                                                    # PyTorch, scipy, ...
# dữ liệu: dataset Kaggle private bio-ext-faces-private (ext.npz) + bio-ext2-faces-private (ext2.npz); trọng số ResNet-18 ở bio-siw-pilot-private
bash seminar2/baselines/run_method.sh ssdg  EXT.npz,EXT2.npz  resnet18-5c106cde.pth  "2022 2023"
bash seminar2/baselines/run_method.sh safas EXT.npz,EXT2.npz  resnet18-5c106cde.pth  "2022 2023"
# tên phương pháp hợp lệ: ssdg safas cfpad lmfdpad patchnet ssan hpdr udgfas drmdnet   (không cần depth)
#                         cdcn maddg rfm anrl amel d2am nasfas                          (cần depth: thêm tham số thứ 5 "--depth depth.npz")
# udgfas: thêm "--mode simsiam" để chạy dòng SimSiam. Các phương pháp hpdr amel d2am udgfas drmdnet nasfas là TỰ CÀI theo bài báo (xem STATUS.md)
bash seminar2/baselines/run_method.sh maddg EXT.npz,EXT2.npz  resnet18-5c106cde.pth  "2022 2023"  "--depth depth.npz"
```
Bản đồ độ sâu giả (cho cdcn/maddg/rfm/anrl): `python seminar2/baselines/make_depth.py --faces EXT.npz,EXT2.npz --out depth.npz` (chạy MỘT lần, vài phút trên GPU; Hòa sẽ chia sẻ sẵn file `depth.npz` trong nhóm, dữ liệu suy ra từ ảnh mặt nên để private, không commit).
- `methods/<tên>/run.py` huấn luyện một phương pháp cho một miền đích và một seed; `run_method.sh` lặp 4 miền đích × các seed và bỏ qua lượt đã có file.
- Kết quả: `scores/<TÊN>_<đích>_s<seed>.npz` (khóa `score`, đủ điểm cho mọi ảnh, cao = thật). Gửi file này cho Hòa; không gửi ảnh.
- Thêm `--smoke` để chạy thử vài bước trên CPU trước khi chạy thật (kiểm tra đường dẫn, dữ liệu, định dạng).
- Mô hình, hàm mất mát và siêu tham số mặc định lấy từ repo gốc; chỉ thay phần nạp dữ liệu và bỏ việc chọn checkpoint/ngưỡng trên miền đích. Chi tiết nằm trong docstring đầu mỗi `run.py`.
- `fasbench.py`: phần chung (chia nguồn/đích, 15% video giữ lại làm val, ghi file điểm).

Trạng thái từng phương pháp: xem `STATUS.md` (được cập nhật khi thêm phương pháp mới).
