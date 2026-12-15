# Ảnh cho phần "Bối cảnh chương sách"

Đặt file vào `seminar1/report/images/` đúng tên bên dưới. Chưa có file thì `main.tex` / `context_b4.tex` hiện khung xám nhắc việc. Ảnh nào đã có sẵn trong `images/` thì dùng luôn.

## Đã có (ảnh thật, lấy từ chương sách và bài báo; đã ghi nguồn trong caption)
| File | Nguồn | Dùng ở |
|---|---|---|
| `fig-iris-fourier.png` | Hình 20.2 chương 20 (mống mắt thật/giả và phổ Fourier; đã lật lại đúng chiều) | Hình 3 |
| `era-2008-msi.png` | Hình 20.4 chương 20 (cấu hình quang của cảm biến đa phổ; đã lật lại đúng chiều) | Hình 4, mốc 2008 |
| `era-2025-freq.png` | Hình 1 bài Cao & Ma (bản đồ tần số trội của phương pháp trước và của phương pháp đề xuất) | Hình 4, mốc 2025 |

Bản gốc trích xuất nằm ở `images/from-chapter/` và `images/from-paper/`.

## Cần bạn tìm (ảnh thật, dạng minh họa bối cảnh, không cần số liệu)
1. **`fig-modalities.png`** (Hình 1, cột lề, ảnh dọc, tỷ lệ rộng:cao khoảng 1:1,1). (Đã bỏ) ba ảnh thật xếp dọc: (a) quét vân tay trên đầu đọc, (b) quét mống mắt bằng máy chuyên dụng, (c) mở khóa bằng khuôn mặt trên điện thoại hoặc laptop.
2. **`fig-spoof-examples.png`** (Hình 2, cột lề, rộng ~5 cm, ảnh đứng hoặc vuông). Các vật giả thật: ngón tay gelatin hoặc silicone làm giả vân tay, kính áp tròng in hoa văn mống mắt, ảnh khuôn mặt in giơ trước camera. Ảnh từ các bài như Matsumoto 2002 hoặc các khảo sát PAD đều được, nhớ ghi nguồn trong caption.
3. (Đã có) `era-2012-dataset.png`: Hình 3 của Yang et al. 2014 (ảnh mẫu CASIA-FASD). `era-2019-domain.png`: Hình 1 của MADDG (CVPR 2019). Hai ảnh này cắt từ PDF bài báo, bản gốc ở `docs/papers-for-figures/`. Các bộ dữ liệu (NUAA, CASIA-FASD, Replay-Attack...) cần ký thỏa thuận cấp phép nên chưa tải về.

Nếu đổi nội dung ảnh, nhớ sửa caption trong `context-body.tex` và ghi nguồn ảnh.

## Cấu trúc file
- `context-body.tex`: nội dung mục bối cảnh (dùng chung cho `main.tex` và `context_b4.tex`).
- `context-macros.tex`: màu, `\figslot`, `\tn`.
- `context-refs.tex`: tài liệu tham khảo dùng ở phần bối cảnh.
- `context_b4.tex`: bản xem trước một trang khổ B4 (không có bảng thuật ngữ; tài liệu tham khảo ở trang 2).
