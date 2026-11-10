# Phân tích mã nguồn bài báo (Cao & Ma, WACV 2025)

Các số liệu "nhóm tự đo" trong báo cáo Seminar 1 (TC4, TC5) đến từ đây.
Mã nguồn chính thức: submodule `docs/UniDefense` (commit `6213c4e`), mô hình ở `model/fsl.py`.

## Chạy lại

    git submodule update --init
    pip install torch torchvision timm
    python analysis/fsl_cost.py docs/UniDefense

Không cần checkpoint: tham số và FLOPs không phụ thuộc trọng số; trọng số ngẫu nhiên đủ để
kiểm tra hai nhánh forward cho cùng đầu ra.

## Kết quả (ảnh 256x256, batch 1, chế độ eval)

| Thành phần | Tham số (M) | GFLOPs |
|---|---|---|
| Bộ mã hóa (ResNet-18 conv1..layer3) | 2,78 | 3,66 |
| Khối giải mã 1 (SIM cần) | 0,59 | 0,53 |
| Khối giải mã 2-3 (chỉ dùng cho mất mát tái tạo) | 0,19 | 1,07 |
| Phép chiếu SIM (theta, phi) | 0,07 | 0,04 |
| Hai khối nhúng 512 kênh + bộ phân loại | 8,40 | 1,12 |
| **Tổng (forward gốc)** | **12,02** | **6,42** |
| Forward rút gọn (bỏ khối giải mã 2-3) | 11,83 | 5,35 |

- FLOPs đếm bằng `torch.utils.flop_counter` (1 MAC = 2 FLOPs), không tính FFT.
- Hai nhánh cho logit trùng khớp (sai khác tuyệt đối lớn nhất 0,0).
- CPU laptop (PyTorch 2.11, CPU): khoảng 122 ms/ảnh (gốc) và 89 ms/ảnh (rút gọn); con số này phụ thuộc máy.

## Các điểm đọc từ `model/fsl.py` và `config_template/ocim/model_fsl.yml`

- DFM: 8 mặt nạ là các vòng một điểm ảnh có khoảng cách l1 = 1..8 tới tâm phổ 16x16 của đặc trưng
  layer3 (`generate_disc(16, i)`); chỉ phủ 142/256 vị trí, thành phần DC và 113 vị trí có l1 > 8
  (tần số cao nhất) không bao giờ bị che. `mc_steps: 3` tức K = 3. DFM chỉ chạy khi
  `np.random.rand() > 0.5`, tức khoảng một nửa số bước huấn luyện.
- Mất mát tái tạo: trọng số chuẩn hóa về [0, 1] theo từng mảnh và dùng dạng (1 + W)|.|,
  khác chút so với W = |.|^alpha trong công thức của bài báo.
- SIM: đặc trưng bộ mã hóa (layer2) và khối giải mã 1 được `detach`; có khởi động cosine 500 bước đầu.
- Suy luận: `forward` luôn chạy cả ba khối giải mã, dù khối 2-3 chỉ phục vụ mất mát khi huấn luyện.
