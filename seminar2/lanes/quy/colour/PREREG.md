# Đăng ký trước: đường tắt nằm ở quan hệ MÀU - ĐỘ SÁNG (viết 22/12/2026, trước khi chạy `probe.py`)

Chỉ chấm lại 6 checkpoint `final` đã có (`fsl_official`, `erm`; seed 2022-2024; ngưỡng EER trên dev). Không huấn luyện.

## Từ phân tích lỗi (đã biết, KHÔNG tính là bằng chứng mới)
1. Sáu mô hình xếp hạng 137 mẫu Unidata/Axon gần như nhau (Spearman 0,73-0,87); FSL giống ResNet-18 như hai seed ResNet-18 giống nhau. Lỗi đi theo ảnh, không theo phương pháp.
2. Làm mờ cả ảnh (`down2x`, C1) chỉ làm 0-5% mặt thật bị gọi là giả. JPEG 95, mắt khó thấy, làm 68-93%. Vậy mất chi tiết không phải nguyên nhân.
3. JPEG 75 có giảm mẫu màu (4:2:0) lật 100%; giữ đủ màu (4:4:4) lật 27-45% (FSL).
4. Kích thước mặt gốc bị loại: trong SynthASpoof cả hai lớp đều khoảng 250 px.
5. Loss khôi phục tần số của FSL tính trên ảnh xám (`rec_out_depth` = 1, mặc định của mã gốc và là cấu hình đang dùng), nên nhánh tần số không thấy màu.

## Giả thuyết
**H-màu.** Mặt thật SynthASpoof do máy sinh ra nên màu nét như độ sáng. Ảnh qua camera hoặc nén thì màu luôn thô hơn độ sáng. Mô hình học "màu thô hơn độ sáng = giả". Người thật nào cũng phải chụp bằng camera nên bị oan.

Đối thủ:
- **H-lượng tử:** dấu do làm tròn hệ số DCT, không do màu.
- **H-nhiễu:** bất kỳ sai khác nhỏ nào cũng lật.
- **H-tông:** do màu tổng thể (trung bình, tương phản), không do chi tiết màu.

## Phép thử (`probe.py`), trên ảnh 256 x 256
400 mặt thật tổng hợp (khác 400 ảnh đã dùng ở `capture/`), 400 mặt giả tổng hợp, toàn bộ Unidata/Axon, 200 mặt thật NUAA.

| Phép | H-màu | H-lượng tử | H-nhiễu | H-tông |
|---|---|---|---|---|
| `chroma_half`: chỉ giảm nửa độ nét màu, không lượng tử | **lật** | không | lật | không |
| `luma_half`: chỉ giảm nửa độ nét độ sáng | không | không | lật | không |
| `both_half`: giảm cả hai | không | không | lật | không |
| `jpeg75_chroma` (chỉ lấy màu từ ảnh nén), `jpeg75_luma` (chỉ lấy độ sáng) | màu >> sáng | cả hai | cả hai | không |
| `noise`: sai khác của JPEG 75 bị xáo vị trí | không | không | **lật** | không |
| `tone_real`: đổi trung bình và độ lệch chuẩn từng kênh theo người thật | không | không | không | **lật** |

## Quy tắc (số của `fsl_official`; `erm` báo kèm)
- **Neo.** `clean` lật ≤ 2%; `ycc` (đổi hệ màu rồi đổi lại) lật ≤ 2%; `jpeg75` lật ≥ 90%; AUC trong bộ khi sạch ≥ 0,99. Trượt thì không đọc gì thêm.
- **M1, gây ra.** *Ủng hộ* nếu `chroma_half` lật ≥ 50% trung bình và ≥ 30% ở mỗi seed, trong khi `luma_half` và `both_half` đều ≤ 10%. *Bác* nếu `chroma_half` lật < 10% trung bình. Còn lại: chưa rõ.
- **M2, tách.** *Ủng hộ* nếu `jpeg75_chroma` lật ít nhất gấp đôi `jpeg75_luma` ở cả 3 seed.
- **M3, trên người thật.** Đo R = log10(năng lượng vành 5-16 của màu / của độ sáng) cho từng mẫu Unidata/Axon. H-màu đoán: R càng thấp thì điểm giả càng cao. *Ủng hộ* nếu Spearman(R, margin) trên mặt thật (n = 75) ≤ -0,3 ở ≥ 5/6 checkpoint. *Bác* nếu > -0,1 ở ≥ 5/6.
- **M4, sửa.** `luma_half` trên người thật làm độ sáng thô ngang màu. *Ủng hộ* nếu tỉ lệ người thật Unidata/Axon bị gọi là giả giảm ≥ 20 điểm và AUC Unidata/Axon tăng ≥ 0,05, trung bình 3 seed.
- **H-nhiễu** được ủng hộ nếu `noise` lật ≥ 50%; **H-tông** nếu `tone_real` lật ≥ 50%.

M1 đạt mà M3, M4 không đạt nghĩa là: đường tắt có thật nhưng **không** giải thích lỗi trên người thật. Phải viết đúng như vậy.

**Cổng sang cải tiến:** M1 đạt, và M3 hoặc M4 đạt. Khi đó mới đăng ký phép huấn luyện (thêm ngẫu nhiên độ thô màu cho cả hai lớp, và loss tần số có kênh màu), trên seed mới 2025-2027.

## Giới hạn biết trước
Sáu checkpoint và 137 mẫu Unidata/Axon đã được nhìn nhiều lần, nên kết quả đạt vẫn cần seed mới. Kiểm nhiều phép: chỉ M1-M4 tính là kiểm định, các số khác là mô tả. Mặt lớn bị thu về 256 nên màu có thể nét lại; R đo sau khi thu, đúng thứ mô hình thấy.
