# Gửi Hòa: thời gian smoke K2 và đề nghị chạy full K3 (17/12/2026)

**Smoke đã chạy (200 bước, 2× Tesla T4, mỗi GPU một lượt, seed 2022, cùng tệp hộp mặt 103.797 khóa):**

| Cấu hình | Cờ | s/bước | Thời gian một lượt | Nguồn |
|---|---|---|---|---|
| full (đối chứng) | không cờ | 0,770 (bước 101-200) | 10,0 phút | `bonus/pseudo_domain/smoke/` (lượt `fsl_official_ctrl_s2022`) |
| nolf | `--lambda-lf 0` | 1,046 (đọc zip lần đầu) | 10,5 phút | `ablation/smoke/` |
| notri | `--lambda-triplet 0` | 1,045 (đọc zip lần đầu) | 10,5 phút | `ablation/smoke/` |
| nodfm | `--disable-dfm` | 0,364 | 7,5 phút | `ablation/smoke/` |
| nosim | `--disable-sim` | 0,364 | 8,0 phút | `ablation/smoke/` |

Cả 5 cấu hình chạy xong, mã thoát 0, cờ đúng trong `results.json`. Cấu hình thứ 6 (Hòa chọn ở H3) chưa có.

**Đề nghị chạy full (K3):** 5 cấu hình × 3 seed (2022-2024) = **15 lượt**, 4.000 bước mỗi lượt, đóng thành 8 kernel (mỗi kernel 2 lượt song song trên 2 T4, riêng một kernel 1 lượt), trên 5 tài khoản `hunhtrungkit`, `tnkiet`, `trunkdabest`, `chunaiu`, `trngthtnhi` (mỗi tài khoản tối đa 2 kernel).

**Ước lượng thời gian:** phần huấn luyện 4.000 bước ở 0,36 đến 1,05 s/bước là 0,4 đến 1,2 giờ mỗi lượt. Phần đánh giá đầy đủ (tập dev, test, NUAA 9.123 ảnh, Unidata/Axon) chưa đo ở cỡ thật, ước khoảng 0,5 giờ. Một kernel vì vậy khoảng 1,5 đến 2,5 giờ phiên GPU, tổng khoảng **12 đến 20 giờ GPU** cho 8 kernel. Quota còn lại của 5 tài khoản trên đủ (mỗi tài khoản trên 20 giờ, kiểm ngày 17/12).

**Lưu ý trước khi gật đầu:** trong smoke, AUC test trong miền đã bằng 1,0 sau 200 bước ở mọi cấu hình, nên PREREG (mục Amendment) lấy AUC gộp khác bộ trên Unidata/Axon làm chỉ số chính, worst-case APCER đồng chính. Tập khác bộ nhỏ (75 thật, 62 giả), 3 seed có thể không đủ thấy khác biệt nhỏ.

**Lệnh (chỉ chạy khi Hòa đồng ý):**
```bash
python seminar2/kaggle/synth/ablation.py boxes  --boxes-file D:/tmp/bm-fin-pull/boxes/synthaspoof_mtcnn_boxes.json.gz
python seminar2/kaggle/synth/ablation.py launch --nuaa-id-file seminar2/data/.nuaa_drive_id   # thêm --dry để chỉ build
```

**Việc nhỏ trên tệp chung (Hòa sửa):** `seminar2/report/main.tex` dòng 137 dẫn `seminar2/results/tests\_20261217/pytest.log`; sau khi dời vào lane, đường dẫn đúng là `seminar2/lanes/kiet/tests/pytest.log`. Bản vá cắt bỏ cũng dời từ `seminar2/patches/` sang `seminar2/lanes/kiet/patches/`; cùng đường cũ này còn ở `README.md` dòng 156 và thông báo lỗi ở `seminar2/train_synthaspoof.py` dòng 218.
