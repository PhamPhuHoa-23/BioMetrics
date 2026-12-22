# Kết quả: chèn dải tần có chỉ ra được nguyên nhân mô hình gọi người thật là giả không?

Chạy 22/12/2026, 3 seed, `fsl_official` và `erm` (ResNet-18), 4.000 bước, máy A100. Quy tắc: `PREREG.md`; chỗ khác: `DEVIATIONS.md`. Số liệu: `results/`.

## Kết luận theo quy tắc đăng ký trước
**Không qua cổng, nên không chạy phần cải tiến (DFI).**

| Quy tắc | Kết quả với `fsl_official` |
|---|---|
| D1, có vành "mù" (chèn thì lật, bỏ thì không thấy) | **bác**: không vành nào, ở cả 3 seed |
| D2, chèn phổ người thật gây ra lỗi | **không đạt**: chỉ NUAA vượt mức 30 điểm ở cả 3 seed; ảnh Unidata chỉ tăng 4-8 điểm, video 7-31 điểm |
| D2, chiều cứu | đạt với `amplitude`, không đạt với `energy` |
| D3, che dải nào của DFM cũng không sửa được lỗi nén | **ủng hộ**: vẫn ≥ 99% mặt thật nén JPEG 75 bị gọi là giả |

## Neo
| Neo | Kết quả |
|---|---|
| A1 chèn lại chính ảnh đó | qua: margin lệch tối đa 0,002 |
| A2 cài dấu ở vành 10 | qua: bỏ vành 10 lỗi tăng 49 điểm, chèn vành 10 lật 98%, các vành khác chèn vào lật 0% |
| A3 cài thừa ở vành 4 và 10 | đúng dạng: bỏ vành 10 chỉ còn tăng 12 điểm; chèn vành 4 lật 46% |
| A4 chèn từ mặt thật tổng hợp khác | `energy` lật 4-14%; `amplitude` lật 5-20% (FSL), 19-56% (ResNet-18). **Kiểu `amplitude` tự nó gây lỗi**, nên số của kiểu này kém tin |
| A5 tái tạo | qua: AUC trong bộ ≥ 0,9996; JPEG 75 lật 97-100%; AUC Unidata/Axon 0,36-0,46, vẫn dưới 0,5 như E1 |

Thước đo tìm được dấu cài sẵn, nên kết quả âm của D1 và D2 đọc được. Riêng `amplitude` thì chưa.

## Vì sao D1 bị bác (THĂM DÒ, nhìn sau khi có số, chưa phải bằng chứng)
Nén JPEG 75 lật 100% mặt thật, nhưng chèn **từng** vành của ảnh nén thì gần như không lật ảnh nào (0-3%). Lỗi chỉ hiện khi chèn nhiều vành cùng lúc (`fsl_official`, seed 2022 / 2023 / 2024):

| Chèn các vành | Mặt thật bị gọi là giả |
|---|---|
| 1-4 | 8 / 4 / 16% |
| 1-5 | 41 / 30 / 71% |
| 1-6 | 86 / 82 / 98% |
| 5-16 | 36 / 18 / 32% |
| 7-16 | 1 / 0 / 1% |
| mọi dải | 100 / 100 / 100% |

Dấu nén như vậy **trải trên nhiều vành, chủ yếu khoảng 3-6**, và từng vành riêng lẻ thì quá yếu. Cách dò từng dải một, dù là bỏ hay chèn, đều không thấy nó. D1 chỉ hỏi về một vành, nên D1 bị bác không có nghĩa là Thuật toán 1 thấy được dấu này.

**Kênh màu** đóng góp lớn: cùng chất lượng 75, giữ đủ kênh màu (4:4:4) chỉ lật 40 / 27 / 45%, còn giảm mẫu kênh màu (4:2:0) lật 100%.

## Chưa trả lời được
- Vì sao mặt người thật Unidata bị gọi là giả (ảnh 45-60%, video 68-83%). Biên độ hay năng lượng từng dải giải thích được ít.
- DFI có giúp không: **chưa thử**, không phải đã thử và hỏng.
- NUAA dao động lớn theo seed (AUC FSL 0,22 / 0,19 / 0,68).

## Checkpoint
12 file (`final` và `best` của 6 lượt) kèm điểm từng ảnh, ở `~/working_space/.work/biometrics/study/base` trên máy Quý, không đưa lên git.
