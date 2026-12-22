# Đăng ký trước: đường tắt do THÊM VÀO, và cách sửa DFM (viết 22/12/2026, trước mọi lượt chạy)

Mọi kernel mang theo file này trong mã nguồn, nên thời điểm đăng ký được Kaggle ghi lại.

## Câu hỏi
Thuật toán 1 và DFM của Cao và Ma tìm đường tắt bằng cách **bỏ** một dải tần rồi xem loss tăng bao nhiêu. Phép đó có bỏ sót đường tắt chỉ lộ ra khi một dấu vết được **thêm vào** không?

Đã biết trước khi viết (nên không tính là bằng chứng mới): C1 của Minh (nén JPEG 95 làm 82% mặt thật tổng hợp bị gọi là giả), H2 (Thuật toán 1 chỉ vào tần số thấp, 1 seed), E1 (AUC khác bộ dưới 0,5), và lượt quay video của lane Quý (FSL seed 2022: AUC trong bộ 0,99998, Unidata/Axon 0,457, NUAA 0,179).

## Phép đo (`diag.py`)
Phổ ảnh chia 17 dải: DC và 16 vành vuông rộng 8 (`bands.py`). Mô hình: `fsl_official` và `erm`, seed 2022-2024, 4.000 bước, checkpoint cuối, ngưỡng EER trên dev. Mỗi nhóm 200 ảnh.
- **Bỏ:** xoá một dải, đo mức tăng lỗi cân bằng tại ngưỡng, và mức tăng CE như Thuật toán 1.
- **Chèn:** lấy một dải từ ảnh cho, đo tỉ lệ mặt thật bị gọi là giả. `paired`: cùng ảnh sau khi nén. `amplitude`: biên độ của ảnh khác, giữ pha. `energy`: chỉ lấy năng lượng dải, giữ nguyên hoa văn trong dải.
- **Cứu:** đưa năng lượng hoặc biên độ của mặt thật tổng hợp vào mặt người thật.
- Mã FSL chấm theo max từng ảnh, bằng đúng mã gốc với lô 1 ảnh.

## Neo (đáp án biết trước)
| # | Loại | Cấu hình | Đáp án | Trượt nghĩa là |
|---|---|---|---|---|
| A1 | suy biến | chèn mọi dải của chính ảnh đó | margin không đổi (dưới 0,05) | phép chèn sai |
| A2 | đối chứng dương | ResNet-18 học với dấu hiệu duy nhất là nhiễu cài ở vành 10 | AUC ≥ 0,99; cả bỏ lẫn chèn có đỉnh ở vành 10 | thước đo hỏng, dừng |
| A3 | dạng của điểm mù | như A2 nhưng cài thừa ở vành 4 và 10 | bỏ từng vành: lỗi tăng ít hơn rõ so với A2; chèn: ít nhất một vành lật được | lập luận "thừa thì bỏ không thấy" yếu đi |
| A4 | đối chứng âm | ảnh cho là mặt thật tổng hợp khác | gần như không lật | phép chèn tự nó gây lỗi; mọi hiệu ứng tính trừ mức này |
| A5 | tái tạo | lượt huấn luyện mới | AUC trong bộ ≥ 0,99; JPEG 75 lật ≥ 90% mặt thật | khác C1 và E1, tìm nguyên nhân trước |

## Quy tắc kết luận phần chẩn đoán (`verdict.py`)
- **D1, điểm mù.** Một vành là "mù" ở một seed nếu chèn nó làm tỉ lệ lật tăng ≥ 10 điểm so với đối chứng, trong khi bỏ nó làm lỗi cân bằng tăng ≤ 1 điểm. Đối chứng là A4 cùng kiểu chèn, hoặc ảnh chưa nén với `paired`. *Ủng hộ* nếu với `fsl_official` có một vành mù ở ≥ 2/3 seed, với ảnh cho là JPEG 75 hoặc một nhóm người thật. *Bác* nếu không vành nào mù ở seed nào. Còn lại: chưa rõ.
- **D2, nguyên nhân.** *Gây ra:* chèn mọi vành từ người thật làm tỉ lệ lật tăng ≥ 30 điểm so với A4, ở ≥ 2/3 seed, với ≥ 2/3 nhóm người thật. *Cứu:* chiều ngược lại làm giảm ≥ 20 điểm, cùng tiêu chí. Báo riêng hai chiều.
- **D3, DFM không sửa được.** *Ủng hộ* nếu che bất kỳ dải nào trong 8 dải đặc trưng của DFM, vẫn ≥ 80% mặt thật nén JPEG 75 bị gọi là giả (trung bình 3 seed).

**Cổng sang phần cải tiến:** D1 không bị bác, và D2 chiều "gây ra" đạt với ít nhất một kiểu chèn. Không qua cổng thì dừng và báo kết quả âm.

## Cải tiến: chèn dải thay cho che dải (DFI, `train_capture.py`)
Giữ công thức DFM: xác suất 0,5 mỗi bước, 3 ứng viên, chọn ứng viên có loss lớn nhất cho từng ảnh. Đổi đúng một thứ: ứng viên không xoá dải mà **lấy một nửa số vành (ngẫu nhiên) từ ảnh khác lớp, giữ nguyên nhãn**. Ảnh giả trong SynthASpoof đã đi qua camera, nên mặt thật nhận được dấu vết camera mà vẫn mang nhãn thật.
Kiểu chèn chọn theo chẩn đoán: `energy` nếu mức lật do nó gây ra (mọi vành, trung bình các nhóm người thật, `fsl_official`) đạt ≥ 50% của `amplitude`, ngược lại `amplitude`.

| Nhánh | Để trả lời |
|---|---|
| `fsl_official`, `erm` | mốc |
| `fsl_dfi` | cải tiến |
| `erm_dfi` | có cần FSL không |
| `fsl_codec`, `erm_codec` | chỉ thêm nén JPEG (p = 0,5, chất lượng 30-95) cho cả hai lớp có đủ không |
| `erm_reallive` | cận trên: 25% mặt thật khi học là mặt NUAA. Dùng dữ liệu người thật nên **không phải phương pháp**. Chỉ đọc trên Unidata/Axon |

Mỗi nhánh 3 seed (2022-2024), 4.000 bước.
- **G1, không hỏng trong bộ:** AUC test ≥ 0,99 và HTER ≤ mốc + 2 điểm.
- **G2, chính:** AUC Unidata/Axon của `fsl_dfi` trừ `fsl_official`: khoảng bootstrap hai tầng **và** khoảng t theo seed cùng loại 0 (`aggregate_k3.py`). NUAA là chỉ số phụ.
- **G3, dùng được:** AUC Unidata/Axon trung bình > 0,5 và cả 3 seed > 0,5.
- **G4, có giá trị riêng:** `fsl_dfi` hơn `fsl_codec` theo tiêu chí G2. Không đạt thì phải viết "không chứng minh được là hơn cách thêm nén ảnh".
- **Kiểm can thiệp:** chẩn đoán lại checkpoint mới; mức lật khi chèn phải giảm. Không giảm thì cách can thiệp hỏng, chưa kết luận về ý tưởng.

## Giới hạn biết trước
Nhiễu giữa các kernel tới 0,14 AUC, nên 3 seed chỉ thấy được hiệu ứng lớn. Unidata/Axon chỉ có 137 mẫu. Chưa có OCIM, nên không kết luận gì về kết quả của paper trên OCIM. Trộn phổ đã có trước (FACT, CVPR 2021); phần của nhóm là phép chẩn đoán và chỗ đặt nó trong DFM. `amplitude` có thể xoá cả dấu hiệu tấn công thật (vân moiré).
