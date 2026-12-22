# Nguồn của từng phương pháp trong Bảng 1 và Bảng 3 của bài báo (tra ngày 22/12/2026)

Cột "Nguồn mã": **chính thức** = repo của tác giả; **cộng đồng** = người khác cài lại, phải ghi rõ như vậy trong báo cáo; **không tìm thấy** = tra web, Papers With Code và trang tác giả đều không có link mã (chưa loại trừ khả năng có mã mà em không tìm ra; ai tìm được thì thêm vào đây).

| Phương pháp (Bảng 1) | Bài báo | Nguồn mã | Người chạy |
|---|---|---|---|
| MADDG | CVPR 2019 | chính thức: github.com/rshaojimmy/MADDoG | Nguyên |
| DR-MD-Net | CVPR 2020, arXiv 2004.01959 | không tìm thấy | tự cài lõi (Nguyên) |
| SSDG | CVPR 2020, arXiv 2004.14043 | chính thức: github.com/taylover-pei/SSDG-CVPR2020 | Nguyên |
| RFM | AAAI 2020 | chính thức: github.com/rshaojimmy/AAAI2020-RFMetaFAS | Nguyên |
| NAS-FAS | TPAMI 2020, arXiv 2011.02062 | không tìm thấy (repo CDCN chỉ chứa CDCN) | tự cài lõi (Kiệt) |
| D2AM | AAAI 2021, arXiv 2105.02453 | không tìm thấy | tự cài lõi (Quý) |
| ANRL | ACM MM 2021, arXiv 2108.02667 | chính thức: github.com/Tencent/TFace, thư mục security/tasks/Face-Anti-Spoofing/ANRL (repo SleepingZky/ANRL_for_FAS chỉ có README trỏ sang TFace); cần bản đồ độ sâu | Hòa |
| AMEL | ACM MM 2022, arXiv 2207.09868 | không tìm thấy | tự cài lõi (Minh) |
| LMFD-PAD | WACV 2022, arXiv 2109.07950 | chính thức: github.com/meilfang/LMFD-PAD | Minh |
| SSAN | CVPR 2022, arXiv 2203.05340 | chính thức: github.com/wangzhuo2019/SSAN | Kiệt |
| PatchNet | CVPR 2022, arXiv 2203.14325 | cộng đồng: github.com/filonenkoa/fas-patchnet (chưa kiểm có đúng bài) | Quý |
| SA-FAS | CVPR 2023, arXiv 2303.13662 | chính thức: github.com/sunyiyou/SAFAS | Kiệt |
| UDG-FAS | ICCV 2023 (Liu et al.) | không tìm thấy; Papers With Code ghi "no code" | tự cài lõi (Hòa) |
| CF-PAD | WACV 2024, arXiv 2308.14551 | chính thức: github.com/meilfang/CF-PAD | Minh |
| HPDR | CVPR 2024 | không tìm thấy (trang dự án của tác giả trả về 404) | tự cài lõi (Minh) |
| FSL (Ours) | WACV 2025 | chính thức: docs/UniDefense (đã có) | Hòa |

| Bảng 3 thêm | Nguồn mã | Người chạy |
|---|---|---|
| DTN (Deep Tree Learning for Zero-shot Face Anti-spoofing, CVPR 2019, Liu et al.) | không tìm thấy | tự cài lõi (Quý) |
| CDCN | chính thức: github.com/ZitongYu/CDCN | Kiệt |
| SimSiam | chính thức (học tự giám sát chung, không riêng chống giả mạo): github.com/facebookresearch/simsiam | Minh |
| ResNet-18 | của nhóm (đã có) | Hòa |

Bảng 2 (HQ-WMCA) không làm vì không có ảnh.

## Quy tắc khi tự cài lại lõi (cho các dòng "tự cài lõi")
- Cài đúng phần cốt lõi mà bài mô tả (hàm mất mát, mô-đun chính), giữ backbone và siêu tham số bài nêu; chỗ bài không nêu thì chọn mặc định hợp lý và ghi lại.
- Trong báo cáo đánh dấu rõ "nhóm tự cài lại theo bài báo, không có mã của tác giả", không so số như thể đó là mã chính thức.
- Trước khi chạy 4 miền đích, kiểm tra nhanh 1 miền đích với số bước ngắn, đảm bảo mô hình học được (AUC trên val nguồn cao hơn ngẫu nhiên rõ rệt).

## Điều đã kiểm trong code (22/12/2026): mỗi repo có định dạng dữ liệu riêng, một số cần thêm bản đồ độ sâu
| Repo | Định dạng dữ liệu nó đọc | Cần thêm |
|---|---|---|
| SSDG | thư mục ảnh + file json (`photo_path`, `photo_label`, `photo_belong_to_video_ID`) | ảnh ghi ra đĩa + json |
| MADDG, RFM | `image_list_real.txt`, `image_list_fake.txt` + bản đồ độ sâu (`*_depth.jpg`) cho ảnh thật, bản đồ độ sâu rỗng cho ảnh giả | **bản đồ độ sâu** của mặt thật |
| SSAN | csv danh sách + bbox + bản đồ độ sâu 32×32 | **bản đồ độ sâu** của mặt thật |
| CDCN | huấn luyện có giám sát độ sâu | **bản đồ độ sâu** của mặt thật |
| SA-FAS, LMFD-PAD, CF-PAD, PatchNet | danh sách ảnh (csv/txt) | chưa thấy yêu cầu độ sâu |
Bản đồ độ sâu của các bài gốc do PRNet ước lượng. Nhóm không có sẵn, nên Hòa sẽ tạo một lần cho toàn bộ ảnh thật (ước lượng độ sâu từ lưới mặt 3D, ảnh giả = bản đồ rỗng) rồi đưa vào dataset chung; báo cáo ghi rõ đây là khác biệt so với bài gốc. Chưa có thì các bạn làm phần không cần độ sâu trước (SSDG, SA-FAS, LMFD-PAD, CF-PAD, PatchNet, các phần tự cài lại).
