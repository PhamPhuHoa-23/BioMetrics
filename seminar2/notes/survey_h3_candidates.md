# Khảo sát cho H3: cơ chế có mã công khai có thể cắm vào FSL (tra 2026-12-20)

Do một agent tra cứu thực hiện, mở 15 trang repo và bài; số dòng đổi ghi "(trang)" là lấy từ trang, "(ước)" là ước lượng. Hai điều tôi kiểm lại trên mã gốc trong kho: SIM chia cho `style_resi.max()` của cả lô (`docs/UniDefense/model/fsl.py:256`), và mã gốc đã có `weight_matrix` chuẩn hóa theo cực đại ở dòng 320 đến 322 (phần trọng số của mất mát tần số), nên Focal Frequency Loss gần như chắc trùng và nên bỏ.

## Bảng ứng viên có mã
| Bài | Cơ chế một câu | Mã, giấy phép | Số dòng đổi |
|---|---|---|---|
| SAM (Foret, ICLR 2021) | Hai lượt tối thiểu hóa mất mát trong lân cận trọng số | davda54/sam, MIT | khoảng 4 dòng (trang) |
| GAC-FAS (Le và Woo, CVPR 2024) | Điểm tăng theo từng miền, căn gradient tổng quát theo ERM | leminhbinh0209/CVPR24-FAS, không ghi giấy phép | 10 đến 30 dòng (ước); cần nhãn miền |
| FACT (Xu, CVPR 2021) | Trộn biên độ phổ giữa hai ảnh, giữ pha | MediaBrain-SJTU/FACT, MIT | khoảng 10 dòng (ước) |
| MixStyle (Zhou, ICLR 2021) | Trộn trung bình và độ lệch chuẩn đặc trưng theo mẫu | KaiyangZhou/mixstyle-release, MIT | 2 dòng gọi cộng module khoảng 50 dòng (trang) |
| SSD (Sehwag, ICLR 2021) | Khoảng cách Mahalanobis trên đặc trưng tự giám sát | inspire-group/SSD, MIT | khoảng 15 dòng (ước) |
| KNN-OOD (Sun, ICML 2022) | Khoảng cách láng giềng thứ k trên đặc trưng chuẩn hóa | deeplearning-wisc/knn-ood, không ghi | khoảng 10 dòng (ước) |
| MbLS (Liu, CVPR 2022) | Phạt tuyến tính khoảng cách logit vượt lề, để hiệu chỉnh | by-liu/MbLS, MIT | 4 dòng (trang) |
| Tent (Wang, ICLR 2021) | Cực tiểu entropy tham số BN lúc kiểm thử | DequanWang/tent, MIT | khoảng 5 dòng (trang); phụ thuộc lô, mâu thuẫn với việc sửa SIM |
| Focal Frequency Loss (Jiang, ICCV 2021) | Trọng số theo từng tần số | EndlessSora/focal-frequency-loss, MIT | 2 dòng; **bỏ**, mã gốc đã có trọng số tương tự |

Không dùng được vì không có mã chính thức hoặc cần cả mạng: FGHV (repo chỉ có README), AMEL, DiVT, TTDG, CA-FAS, FSDA, SSAN, SA-FAS, IADG, FLIP, DGUA-FAS, RobustNet ISW.

## Năm thí nghiệm một thay đổi, xếp hạng
Mỗi thí nghiệm 3 seed, có hàng đối chứng cùng seed, sàng trên tập nhỏ cố định trước khi chạy đầy đủ; số sàng không vào báo cáo.
1. **SIM theo từng mẫu (không cần bài ngoài, 1 dòng):** đổi `.max()` thành `.max(-1, keepdim=True).values`. Kiểm bất biến: chấm một mẫu trong 20 lô xáo trộn; bản gốc phải lệch trên 1e-6, bản sửa không quá 1e-6. Khớp trực tiếp Hạn chế 1 của báo cáo.
2. **SAM** (dự phòng GAC-FAS): chỉ đổi bộ tối ưu. Rủi ro: dữ liệu thuần tổng hợp không có nhãn miền.
3. **FACT trộn biên độ trong SynthASpoof.** Trộn tổng hợp với tổng hợp không thêm phong cách thật; thêm ảnh thật không nhãn thì đổi giao thức nên phải hỏi nhóm trước.
4. **KNN hoặc Mahalanobis trên đặc trưng 512 chiều**, chấm sau huấn luyện, không tốn GPU huấn luyện. Rủi ro: mặt thật nằm xa ngân hàng tổng hợp nên điểm có thể đảo dấu; kiểm dấu trước.
5. **MixStyle sau tầng 1 và 2 của bộ mã hóa** (p=0,5, alpha=0,1); phép kiểm bất biến của mục 1 vẫn phải đạt.

## Cổng chấp nhận phải sửa theo số đo của nhóm
Agent đề xuất cổng chung "HTER thật cải thiện ít nhất max(2·S, 1 điểm)". Với E1, cơ sở chéo miền đang dưới mức ngẫu nhiên và điểm NUAA bão hòa (`error_analysis_e1.md`), nên HTER chéo miền không đo được tiến bộ. Cổng nên đặt trên các phép đo còn đọc được: (a) bất biến theo lô cho mục 1; (b) AUC theo lát cắt của Unidata/Axon, đặc biệt "thật dạng video so với in A4" và tỉ lệ mặt thật video bị gọi là giả; (c) HTER trong miền không tăng quá 1 điểm. Cổng ghi vào PREREG trước khi chạy.
