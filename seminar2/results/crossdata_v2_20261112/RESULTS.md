# Thử khác bộ lần 2: FSL so với ResNet-18 trên mẫu Unidata và Axon (2026-11-12)

> Một seed mỗi mô hình. Số chính thức (6 seed): `../crossdata_allseeds_20261113/RESULTS.md`.

Kernel `daosyduyminh/biometrics-s2-crossdata-v2` (CPU, chỉ suy luận). Cùng dữ liệu, tiền xử lý và cách chấm như lần 1
(`../crossdata_20261112/RESULTS.md`): 75 mẫu thật, 62 mẫu giả, MTCNN phóng khung 1,3 lần, video lấy 8 khung.
Checkpoint: seed 2022 của NUAA lần 2 (`../nuaa_v2_20261112/`), dataset riêng tư `daosyduyminh/biometrics-s2-nuaa-v2-ckpt`:
FSL chọn theo quy tắc của mã (bước 1.250), FSL bước cuối, ResNet-18 (bản chọn theo mã trùng bước cuối, bước 3.000,
nên chỉ báo một dòng). Số liệu thô: `crossdata_results.json`; khoảng tin cậy: `bootstrap.py` sinh `bootstrap_ci.json`
(2.000 lần lấy mẫu lại, riêng tập thật và tập giả, seed 0; hiệu số ghép cặp dùng cùng một mẫu lại cho hai mô hình).

AUC so với người thật (khoảng tin cậy 95%):

| Nhóm mẫu | Số mẫu | FSL, chọn theo mã | FSL, bước cuối | ResNet-18 | FSL trừ ResNet-18 (ghép cặp) |
|---|---|---|---|---|---|
| Ảnh in A4 | 9 | 0,893 (0,81; 0,96) | 0,858 | **0,936** (0,86; 0,99) | −0,043 (−0,10; 0,00) |
| Ảnh in cắt rời | 9 | 0,593 (0,38; 0,78) | 0,560 | 0,541 (0,33; 0,74) | +0,052 (−0,03; 0,14) |
| Phát lại qua màn hình | 24 | 0,611 (0,46; 0,75) | 0,637 | 0,671 (0,52; 0,80) | −0,060 (−0,14; 0,01) |
| Mặt ma-nơ-canh 3D | 20 | 0,126 (0,06; 0,20) | 0,059 | 0,108 (0,05; 0,18) | +0,018 (−0,07; 0,10) |
| **Gộp mọi tấn công** | 62 | **0,493** (0,39; 0,60) | 0,472 | **0,509** (0,41; 0,61) | **−0,016** (−0,07; 0,04) |

Tại ngưỡng mặc định 0,5 (hai mô hình có ngưỡng train khác nhau nên so ở cùng ngưỡng 0,5): APCER gộp FSL 79,0%,
ResNet-18 80,6%; ma-nơ-canh lọt 100% ở cả hai; BPCER FSL 12,0%, ResNet-18 4,0%.

## Đọc kết quả

- **Sang camera và vật liệu mới, FSL không tổng quát hóa tốt hơn một ResNet-18 thường.** AUC gộp 0,493 so với 0,509;
  hiệu số ghép cặp −0,016, khoảng tin cậy chứa 0. Cả hai cùng ngang đoán bừa.
- **Lỗi giống nhau ở cả hai mô hình:** ảnh in A4 (cùng họ với NUAA) bắt được, ma-nơ-canh lọt hoàn toàn. Vậy sụp đổ khi
  sang miền mới đến từ dữ liệu huấn luyện (NUAA nhỏ, chỉ có ảnh in), không phải từ riêng kiến trúc FSL.
- **Kết quả lặp lại:** checkpoint FSL lần 2 (khác seed engine, khác bước) cho AUC gộp 0,493, gần như trùng checkpoint
  lần 1 (0,494). Kết luận "ngang đoán bừa" không phụ thuộc một lần chạy may rủi.
- Không phải phép thử công bằng cho FSL theo đúng bài báo: bài báo học trên ba bộ nguồn đa dạng, tại đây chỉ học trên
  NUAA. Điều đo được là: với một bộ huấn luyện nhỏ và hẹp, các thành phần DFM và SIM không bù được thiếu đa dạng dữ liệu.

## Giới hạn

- Một seed (2022) cho mỗi mô hình; mẫu thử nhỏ (9 đến 24 mỗi loại); ma-nơ-canh chụp khác bối cảnh với người thật.
- ResNet-18 seed 2022 là seed tốt nhất của ResNet-18 trên NUAA (bước cuối 9,62%); seed 2024 sụp trên NUAA nhưng
  không có checkpoint để thử ở đây.
