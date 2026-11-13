# Thử khác bộ trên mọi seed: FSL so với ResNet-18 (2026-11-13)

Kernel `trunkdabest/biometrics-s2-crossdata-allseeds` (CPU, chỉ suy luận), dataset riêng tư
`trunkdabest/biometrics-s2-nuaa-allseeds-ckpt` (30 checkpoint, cũng có trên GitHub Release `checkpoints-nuaa-20261113`).
Cùng dữ liệu, tiền xử lý và cách chấm như `../crossdata_v2_20261112/`: 75 mẫu thật, 62 mẫu giả, MTCNN phóng khung 1,3 lần,
video lấy 8 khung. Mô hình: FSL và ResNet-18 ở 6 seed (2022, 2025 đến 2029; seed 2023, 2024 của lần 2 không lưu
checkpoint), mỗi seed hai checkpoint (chọn theo quy tắc của mã, và bước cuối 3.000); thêm FSL K=4 ở seed 2022 đến 2024.
Kiểm tra lặp lại: điểm của FSL và ResNet-18 seed 2022 khớp lần 2 tới sai số 4×10⁻⁷.

Số liệu thô: `crossdata_results.json`. `bootstrap.py` sinh `bootstrap_ci.json`: khoảng tin cậy 95% lấy mẫu lại cả seed lẫn
mẫu thử (2.000 lần, seed 0); hiệu số ghép theo số seed và dùng cùng một mẫu lại cho hai mô hình.

AUC so với người thật, trung bình 6 seed (khoảng tin cậy 95%), checkpoint chọn theo quy tắc của mã:

| Nhóm mẫu | Số mẫu | FSL | ResNet-18 | FSL trừ ResNet-18 | Số seed FSL hơn |
|---|---|---|---|---|---|
| Ảnh in A4 | 9 | 0,879 (0,75; 0,97) | 0,912 (0,81; 0,97) | −0,033 (−0,13; 0,03) | 2/6 |
| Ảnh in cắt rời | 9 | 0,568 (0,35; 0,78) | 0,609 (0,42; 0,79) | −0,041 (−0,19; 0,12) | 3/6 |
| Phát lại qua màn hình | 24 | 0,605 (0,44; 0,75) | 0,669 (0,53; 0,80) | −0,063 (−0,12; −0,01) | 0/6 |
| Mặt ma-nơ-canh 3D | 20 | 0,095 (0,04; 0,16) | 0,127 (0,07; 0,20) | −0,033 (−0,10; 0,04) | 1/6 |
| **Gộp mọi tấn công** | 62 | **0,475** (0,37; 0,58) | **0,521** (0,42; 0,62) | **−0,046** (−0,092; −0,004) | **0/6** |

Bước cuối: AUC gộp FSL 0,489, ResNet-18 0,512, hiệu số −0,023 (−0,090; 0,047), FSL hơn ở 2/6 seed.
FSL K=4 (3 seed): AUC gộp 0,488 ở cả hai checkpoint. AUC gộp theo seed: FSL 0,46 đến 0,49, ResNet-18 0,47 đến 0,58.
Ở ngưỡng 0,5, trung bình 6 seed: lọt qua FSL 83%, ResNet-18 80%; người thật bị chặn nhầm 6% ở cả hai.
Theo vật liệu (FSL, ngưỡng 0,5, trung bình 6 seed): ảnh in A4 lọt 52%, cắt rời 96%, phát lại 75%, ma-nơ-canh 100%.

## Đọc kết quả

- **FSL không tổng quát hóa tốt hơn ResNet-18 ở seed nào.** Với checkpoint chọn theo mã, ResNet-18 có AUC gộp cao hơn ở
  cả 6 seed; với checkpoint bước cuối, FSL hơn ở 2 seed. Chênh lệch nhỏ (khoảng 0,02 đến 0,05 AUC) so với khoảng cách tới
  một bộ dò dùng được; khoảng tin cậy ở bước cuối chứa 0.
- **Cả hai mô hình đều quanh mức đoán bừa, ở mọi seed.** Không seed nào của mô hình nào vượt 0,61 AUC gộp. Kết luận ở lần
  thử một seed (`../crossdata_v2_20261112/`) đứng vững khi có 6 seed.
- **Lỗi giống nhau:** ảnh in A4 (cùng họ với NUAA) bắt được, ma-nơ-canh lọt gần hết ở mọi seed. Sụp đổ đến từ dữ liệu
  huấn luyện hẹp, không riêng kiến trúc nào; K=4 cũng không đổi điều này.
- Điểm NUAA tốt hơn không đi kèm khác bộ tốt hơn: tương quan giữa HTER trên NUAA và AUC gộp khác bộ là r = 0,32 qua 30
  checkpoint (các checkpoint cùng seed không độc lập, nên chỉ mang tính mô tả).
- Không phải phép thử công bằng cho FSL theo bài báo: bài báo học trên ba bộ nguồn đa dạng, ở đây chỉ học trên NUAA.

## Giới hạn

- Mẫu thử nhỏ (9 đến 24 mỗi loại); ma-nơ-canh chụp khác bối cảnh với người thật.
- 6 seed, không phải 8: seed 2023, 2024 của lần chạy 2 không có checkpoint.
