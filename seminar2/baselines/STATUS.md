# Trạng thái chuẩn bị từng phương pháp (cập nhật 22/12/2026)
"Đã chạy thử" = chạy `--smoke` trên CPU với ít ảnh, chỉ để kiểm tra đường ống; CHƯA có lượt huấn luyện đầy đủ nào được chạy cho phương pháp nào.

| Phương pháp | Mã gốc | Trạng thái | Ghi chú |
|---|---|---|---|
| SSDG | chính thức | bộ chạy xong, đã chạy thử | sửa 2 chỗ code gốc không chạy với PyTorch mới (lớp GRL, lệnh .cuda() cứng) |
| SA-FAS | chính thức | bộ chạy xong, đã chạy thử | tăng cường ảnh viết lại trên GPU; ảnh test cắt giữa 0.9 diện tích thay vì cắt ngẫu nhiên |
| MADDG, RFM, SSAN, ANRL, CDCN | chính thức | chưa làm | cần bản đồ độ sâu |
| LMFD-PAD, CF-PAD | chính thức | chưa làm | |
| PatchNet | mã cộng đồng | chưa làm | |
| DR-MD-Net, NAS-FAS, D2AM, AMEL, UDG-FAS, HPDR, DTN | không có | chưa làm | tự cài lõi |
