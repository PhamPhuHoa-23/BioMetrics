# Ôn vấn đáp: K3, tắt từng thành phần trên mã gốc (issue #14, mục 4)

Nguồn: `seminar2/lanes/minh/k3/RESULT.md`, `summary.json`, `hter.json`; thiết kế ở `ablation/PREREG.md`; công tắc ở `patches/ablation_switches.py` và test của nó.

## Ai làm phần nào

- **Kiệt:** thiết kế (5 cấu hình, 3 seed, quy tắc kết luận đăng ký trước ngày 17/12), bản vá `--disable-dfm`, `--disable-sim`, test của công tắc, smoke 200 bước trên 2 T4, script tổng hợp `ablation/aggregate_k3.py`.
- **Minh:** đẩy kernel `vkhoinguyen/bm-k3-ablation` (15 lượt, 4,66 giờ, 2 T4), kéo kết quả về, chạy script tổng hợp của Kiệt, viết `RESULT.md`. Kết quả nằm ở lane Minh vì Minh chạy kernel.

Khi vấn đáp, nói đúng như trên.

## Thí nghiệm trong một câu

Trên SynthASpoof, chạy mã gốc của tác giả 5 cấu hình (FSL đầy đủ, bỏ mất mát tái tạo, bỏ mất mát bộ ba, tắt DFM, tắt SIM) × 3 seed, rồi so từng cấu hình với FSL đầy đủ chạy cùng kernel, ghép cặp theo seed và theo ảnh.

## Kết quả

- Tập thử trong bộ đã bão hòa: AUC 99,99 đến 100, HTER 0,14% đến 0,27%. Ở đây không thể thấy được một thành phần làm kết quả kém đi.
- Khác bộ, FSL đầy đủ: AUC Unidata/Axon 40,75 ± 0,99, NUAA 20,46 ± 6,06, đều dưới mức đoán ngẫu nhiên.
- 20 phép so ghép cặp (4 cấu hình × 5 lát: tập thử, Unidata/Axon gộp, chỉ ảnh, chỉ video, NUAA): cả 20 "chưa phát hiện khác biệt", vì khoảng tin cậy chứa 0.
- Hiệu số lớn nhất: bỏ mất mát tái tạo trên Unidata/Axon, +4,96 điểm, khoảng tin cậy (−1,35; 11,88).
- Cùng mã, cùng seed, chạy ở kernel khác lệch tới 13,9 điểm (Unidata/Axon) và 9,7 điểm (NUAA). Mọi hiệu số của K3 nhỏ hơn mức này.

## Câu hỏi có thể gặp

1. **Bài báo nói mỗi thành phần đều giúp, sao nhóm không thấy?** Bài báo học trên 3 miền nguồn của OCIM. Nhóm chỉ có một nguồn tổng hợp, tập thử trong bộ đã bão hòa, còn khác bộ thì cả hai mô hình đều dưới 50. Không còn khoảng trống cho DFM hay SIM thu hẹp. Kết quả cho thấy lợi ích không mang sang được bối cảnh một nguồn. Nó không chứng minh các thành phần vô dụng trên OCIM.
2. **"Chưa phát hiện khác biệt" có phải là "bằng nhau" không?** Không. 3 seed và 137 mẫu Unidata/Axon không đủ để thấy hiệu ứng nhỏ.
3. **Tắt DFM thế nào mà vẫn công bằng?** Đồng xu chọn có che hay không vẫn được tung, nên luồng số ngẫu nhiên của NumPy giữ nguyên; chỉ là không che. Test kiểm rằng khi tắt thì `mc_mask` không được gọi và kết quả bằng nhánh không che.
4. **Tắt SIM thế nào?** SIM thành phép đồng nhất trên F'; bộ giải mã và mất mát tái tạo giữ nguyên, nên chỉ một thứ thay đổi.
5. **Sao số khác bộ dao động lớn vậy?** Mã huấn luyện không bật chế độ tất định của cuDNN, nên GPU tự cho kết quả hơi khác mỗi lần chạy. Nhóm đo được mức này bằng cách chạy lại cùng seed ở 4 kernel.
6. **Đối chứng là gì?** FSL đầy đủ chạy ngay trong cùng kernel (mục Amendment của PREREG). Bản PREREG đầu tiên định dùng lượt E1 của Minh làm đối chứng; chạy cùng kernel thì đối chứng và cấu hình bị tắt chung máy, chung phiên bản mã.
7. **Khoảng tin cậy tính thế nào?** Bootstrap hai tầng, lấy lại seed rồi lấy lại ảnh, 2.000 lần (`paired_cluster_bootstrap_ci` trong `seminar2/eval/aggregate_runs.py`). Có thêm khoảng tin cậy t theo seed, và cả hai đều chứa 0.

Nên tự chạy lại phép tổng hợp một lần trước buổi vấn đáp (lệnh ở `minh/k3/RESULT.md`, chỉ cần CPU).
