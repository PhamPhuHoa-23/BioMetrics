# Trạng thái chuẩn bị từng phương pháp (cập nhật 22/12/2026)
"Đã chạy thử" = chạy `--smoke` trên CPU với ít ảnh, chỉ để kiểm tra đường ống; CHƯA có lượt huấn luyện đầy đủ nào được chạy cho phương pháp nào.

| Phương pháp | Mã gốc | Trạng thái | Ghi chú |
|---|---|---|---|
| SSDG | chính thức | bộ chạy xong, đã chạy thử | sửa 2 chỗ code gốc không chạy với PyTorch mới (lớp GRL, lệnh .cuda() cứng) |
| SA-FAS | chính thức | bộ chạy xong, đã chạy thử | tăng cường ảnh viết lại trên GPU; ảnh test cắt giữa 0.9 diện tích thay vì cắt ngẫu nhiên |
| CDCN | chính thức (mô hình) | bộ chạy xong, đã chạy thử | vòng huấn luyện viết lại (script gốc kiểu Python 2, gắn cứng OULU); cần `depth.npz` |
| MADDG | chính thức (MADDoG) | bộ chạy xong, đã chạy thử | 2 giai đoạn như bản gốc; sửa 4 lỗi code gốc với PyTorch mới; cần `depth.npz` |
| RFM | chính thức | bộ chạy xong, đã chạy thử | vòng meta-learning giữ nguyên; cần `depth.npz` |
| SSAN (bản SSAN-R, ResNet-18) | chính thức | bộ chạy xong, đã chạy thử | KHÔNG cần depth. Lưu ý code phát hành: lớp GRL không đảo gradient (backward trong nn.Module không được autograd gọi) và khối AdaIN bỏ qua 2 conv; giữ nguyên làm mặc định, `--fix-grl` chạy đúng ý bài báo (báo cáo thành dòng riêng) |
| ANRL | chính thức (TFace) | bộ chạy xong, đã chạy thử | repo để trống optimizer/lr/batch trong config → dùng Adam 1e-3, wd 5e-5, 10 thật + 10 giả/miền (ghi rõ trong báo cáo); cần `depth.npz`; chạy thử CPU rất chậm (bình thường, mô hình nặng)
| LMFD-PAD | chính thức | bộ chạy xong, đã chạy thử | backbone ResNet-50 cần tải trọng số ImageNet (cần mạng) hoặc `--weights50`; chọn checkpoint/dừng sớm theo AUC trên val nguồn thay vì trên đích |
| CF-PAD | chính thức | bộ chạy xong, đã chạy thử | dùng ResNet-18 (chuỗi mặc định resnet50d của tác giả không có trong bảng trọng số) |
| PatchNet | mã cộng đồng (không chính thức) | bộ chạy xong, đã chạy thử | dùng hàm mất mát của repo cộng đồng + ResNet-18 như bài gốc; phải ghi "cài lại bởi cộng đồng" |
| DR-MD-Net, NAS-FAS, D2AM, AMEL, UDG-FAS, HPDR, DTN | không có | chưa làm | tự cài lõi |

Bản đồ độ sâu giả (cdcn, maddg, rfm, anrl): `make_depth.py` dựng mặt 3D bằng 3DDFA-V2 (PyTorch, trọng số có sẵn trong repo) rồi lấy z của các đỉnh làm bản đồ 32x32. Cùng loại nguồn với PRNet của bài gốc (khớp mô hình mặt 3D) nhưng là mạng khác — phải ghi rõ trong báo cáo. Đã kiểm bằng mắt: ra hình mặt có mũi, đúng tư thế. Bản MiDaS (`--method midas`) chỉ ra hình mái vòm nên không dùng.
