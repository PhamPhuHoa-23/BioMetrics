# Kết quả bảng so sánh chính (giao thức OCIM, 30/12/2026)

Huấn luyện trên ba bộ, kiểm thử trên bộ còn lại, lần lượt cả bốn bộ OULU-NPU, CASIA-FASD, NUAA (thay Replay-Attack), MSU-MFSD. Seed 2022, 2023, 2025. Tổng 156 lượt.

**Kết luận ngắn**
- FSL đạt AUC trung bình 88,3%, đứng thứ 6 trong 12 mô hình. Cao nhất là LMFD-PAD (92,7%).
- FSL chưa hơn ResNet-18: chênh lệch AUC −0,5 điểm, khoảng tin cậy 95% [−2,3; 1,1].
- Chưa thấy DFM có ích: FSL so với FSL tắt DFM chênh −0,7 điểm [−2,4; 0,8].
- Bài báo ghi FSL đạt AUC 97,86%, HTER 7,40%. Nhóm chưa đạt mức này. Dữ liệu và số bước huấn luyện của nhóm khác bài báo nên hai con số không so trực tiếp được.

Mọi số là phần trăm, trung bình ± độ lệch chuẩn của ba seed. AUC cao là tốt, HTER thấp là tốt.

## AUC
| Phương pháp | OULU-NPU | CASIA-FASD | NUAA | MSU-MFSD | Trung bình | KTC 95% |
|---|---|---|---|---|---|---|
| LMFD-PAD | 89,6 ± 1,7 | 94,5 ± 1,5 | 95,4 ± 3,8 | 91,4 ± 1,1 | 92,7 ± 1,6 | [90,8; 94,4] |
| SA-FAS | 92,7 ± 0,3 | 92,2 ± 2,0 | 94,3 ± 2,9 | 85,7 ± 3,2 | 91,3 ± 1,4 | [89,0; 93,4] |
| SSDG | 92,3 ± 1,1 | 91,6 ± 0,9 | 93,0 ± 1,9 | 84,8 ± 3,6 | 90,4 ± 0,8 | [87,6; 92,8] |
| SSAN | 91,9 ± 0,8 | 89,6 ± 5,7 | 88,5 ± 0,5 | 88,9 ± 3,2 | 89,7 ± 1,3 | [86,2; 92,7] |
| ResNet-18 | 90,7 ± 2,5 | 88,8 ± 2,0 | 90,9 ± 8,3 | 84,8 ± 3,9 | 88,8 ± 2,7 | [86,5; 90,9] |
| FSL | 93,4 ± 1,0 | 84,7 ± 0,8 | 90,7 ± 3,3 | 84,5 ± 2,1 | 88,3 ± 0,4 | [85,6; 90,8] |
| CF-PAD | 80,5 ± 1,2 | 90,9 ± 1,4 | 92,8 ± 2,0 | 88,0 ± 1,2 | 88,0 ± 1,1 | [85,7; 90,3] |
| PatchNet | 79,0 ± 3,4 | 88,1 ± 2,9 | 98,4 ± 0,7 | 82,5 ± 4,0 | 87,0 ± 1,4 | [84,9; 89,0] |
| ANRL | 86,2 ± 0,6 | 74,8 ± 1,3 | 79,0 ± 2,9 | 81,3 ± 2,4 | 80,3 ± 0,9 | [76,4; 83,9] |
| MADDG | 79,2 ± 1,4 | 67,6 ± 0,7 | 72,6 ± 5,2 | 76,7 ± 1,9 | 74,0 ± 1,0 | [69,7; 78,0] |
| RFM | 78,3 ± 1,6 | 60,4 ± 10,3 | 92,5 ± 3,3 | 49,8 ± 12,4 | 70,3 ± 5,3 | [67,2; 73,2] |
| CDCN | 80,3 ± 1,2 | 56,9 ± 3,6 | 72,0 ± 0,5 | 64,8 ± 1,7 | 68,5 ± 1,6 | [64,6; 72,3] |

## HTER
| Phương pháp | OULU-NPU | CASIA-FASD | NUAA | MSU-MFSD | Trung bình | HTER* |
|---|---|---|---|---|---|---|
| LMFD-PAD | 22,7 ± 0,5 | 17,0 ± 2,9 | 10,8 ± 0,8 | 17,4 ± 2,4 | 17,0 ± 0,6 | 15,2 ± 3,5 |
| SA-FAS | 17,0 ± 2,6 | 17,9 ± 0,9 | 23,7 ± 8,2 | 22,0 ± 5,7 | 20,1 ± 4,1 | 16,5 ± 2,8 |
| SSDG | 24,7 ± 1,3 | 17,2 ± 1,6 | 35,2 ± 8,5 | 24,1 ± 2,8 | 25,3 ± 2,9 | 17,1 ± 1,1 |
| SSAN | 21,6 ± 0,8 | 19,1 ± 4,9 | 11,4 ± 3,8 | 19,0 ± 4,3 | 17,8 ± 0,4 | 17,7 ± 1,8 |
| ResNet-18 | 18,7 ± 3,3 | 24,0 ± 1,1 | 20,0 ± 6,2 | 23,2 ± 1,3 | 21,5 ± 2,2 | 18,9 ± 2,5 |
| FSL | 17,3 ± 1,5 | 24,4 ± 1,3 | 24,1 ± 2,9 | 24,3 ± 2,8 | 22,5 ± 0,5 | 19,3 ± 1,5 |
| CF-PAD | 29,2 ± 1,4 | 17,4 ± 0,4 | 17,8 ± 4,8 | 17,3 ± 3,2 | 20,4 ± 1,7 | 19,0 ± 0,5 |
| PatchNet | 23,2 ± 1,8 | 21,2 ± 3,2 | 11,7 ± 7,4 | 27,4 ± 6,6 | 20,9 ± 0,2 | 17,8 ± 1,0 |
| ANRL | 26,5 ± 0,9 | 38,0 ± 1,9 | 26,3 ± 6,7 | 29,0 ± 0,8 | 29,9 ± 1,5 | 27,6 ± 1,8 |
| MADDG | 29,2 ± 0,4 | 34,3 ± 2,2 | 35,8 ± 6,4 | 30,2 ± 4,5 | 32,4 ± 1,8 | 32,4 ± 0,5 |
| RFM | 29,4 ± 1,6 | 40,0 ± 7,3 | 16,4 ± 6,0 | 50,8 ± 10,7 | 34,2 ± 3,1 | 34,6 ± 3,9 |
| CDCN | 26,8 ± 2,2 | 44,3 ± 0,8 | 39,2 ± 2,7 | 36,1 ± 1,3 | 36,6 ± 0,2 | 39,8 ± 1,3 |

HTER dùng ngưỡng chọn trên tập kiểm định của bộ nguồn. HTER* chọn ngưỡng ngay trên bộ đích như mã của tác giả, chỉ để đối chiếu với bài báo.

## FSL so với từng phương pháp
| So với | Chênh lệch AUC | KTC 95% |
|---|---|---|
| LMFD-PAD | -4,4 | [-6,5; -2,4] |
| SA-FAS | -2,9 | [-4,8; -1,3] |
| SSDG | -2,1 | [-3,7; -0,4] |
| SSAN | -1,4 | [-3,6; 0,7] |
| ResNet-18 | -0,5 | [-2,3; 1,1] |
| CF-PAD | 0,3 | [-1,6; 2,1] |
| PatchNet | 1,3 | [-1,3; 3,5] |
| ANRL | 8,0 | [4,6; 11,4] |
| MADDG | 14,3 | [10,7; 17,9] |
| RFM | 18,1 | [14,8; 21,4] |
| CDCN | 19,8 | [15,9; 23,8] |

Số âm là FSL thấp hơn. Khoảng tin cậy chứa 0 thì chưa kết luận được bên nào hơn.

## Đóng góp của DFM
| Mô hình | OULU-NPU | CASIA-FASD | NUAA | MSU-MFSD | AUC trung bình | HTER trung bình | FSL trừ (KTC 95%) |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 90,7 ± 2,5 | 88,8 ± 2,0 | 90,9 ± 8,3 | 84,8 ± 3,9 | 88,8 ± 2,7 | 21,5 ± 2,2 | -0,5 [-2,3; 1,1] |
| FSL tắt DFM | 93,0 ± 1,7 | 88,0 ± 2,0 | 88,7 ± 9,1 | 86,2 ± 2,2 | 89,0 ± 2,6 | 20,5 ± 3,2 | -0,7 [-2,4; 0,8] |
| FSL | 93,4 ± 1,0 | 84,7 ± 0,8 | 90,7 ± 3,3 | 84,5 ± 2,1 | 88,3 ± 0,4 | 22,5 ± 0,5 |  |

## Lưu ý khi dùng số
- Điểm của một video là trung bình điểm các khung hình. Khoảng tin cậy lấy mẫu lại video 1.000 lần, chưa tính dao động giữa các seed.
- FSL, FSL tắt DFM và ResNet-18 huấn luyện 2.000 bước. Các phương pháp khác dùng siêu tham số riêng, số bước khác nhau.
- Ba mô hình này chỉ đổi seed khởi tạo, thứ tự lấy ảnh giống nhau ở cả ba seed, nên độ lệch chuẩn có thể thấp hơn thực tế.
- 18 trong 36 lượt của ba mô hình này (12 lượt seed 2022, 6 lượt seed 2025) chạy trên laptop của Hòa (RTX 4060 8 GB), 18 lượt còn lại chạy trên RTX PRO 6000.
- RFM trên CASIA-FASD, MSU-MFSD và CDCN trên CASIA-FASD có AUC rất thấp (từng lượt từ 42% đến 72%) dù AUC trên tập kiểm định vẫn trên 91%. Cần xem lại hai phương pháp này trước khi đưa vào báo cáo đồ án.
- HPDR và các phương pháp nhóm tự cài theo bài báo không nằm trong bảng.

## Các file
- `per_run.csv`: AUC, HTER của từng lượt (mở được bằng Excel).
- `summary.json`: số trung bình và khoảng tin cậy.
- `scores.npz`: điểm của từng ảnh. Khóa có dạng `tên phương pháp|bộ đích|seed`.
- `summarise.py`: tính lại mọi bảng ở trên từ `scores.npz`.
