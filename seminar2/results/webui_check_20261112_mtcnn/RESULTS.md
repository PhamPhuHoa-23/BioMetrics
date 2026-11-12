# Kiểm web demo với bộ dò mặt MTCNN (2026-11-12)

Kernel `daosyduyminh/biometrics-s2-webui-check-v2` (CPU), cùng checkpoint FSL seed 2022 như `../webui_check_20261112/`.
Thay đổi duy nhất: bộ dò mặt đổi từ Haar sang MTCNN (facenet-pytorch, ngưỡng tin cậy 0,9), ảnh được đệm viền 25% trước
khi dò để bắt được ảnh đã cắt sát mặt; nếu không cài facenet-pytorch thì tự quay về Haar (`demo/infer.py`).

| Hạng mục | Haar (bản cũ) | MTCNN (bản này) |
|---|---|---|
| Dò thấy mặt trên 6 ảnh NUAA cắt sát (162 đến 252 px) | 3/6 | **6/6** |
| Nhãn đúng trên 6 ảnh đó | 3/3 ảnh dò được | 6/6 |
| 20 ảnh test, chế độ ảnh đã cắt, ngưỡng 0,057 | 20/20 | 20/20 |
| Chênh lệch API so với gọi mô hình trực tiếp | 0,0 | 0.0 |
| Trang và file tĩnh | 200 | 200 |

Ảnh chụp giao diện (ui_live.png, ui_spoof.png) có mặt người trong NUAA nên không đưa vào git.
