# H2: kiểm chứng đường tắt tần số trên checkpoint của nhóm (17/12/2026)

> **Mức chắc chắn thấp.** Chỉ một bộ nguồn nhỏ (NUAA, dựng lại từ ảnh thô), một bộ đích 137 mẫu, không phải giao thức của bài báo. Các câu dưới đây mô tả mô hình của nhóm trên dữ liệu này, không kết luận gì về FSL nói chung hay về bài báo. Xem thêm mục "SiW-Mv2" cuối file: trên dữ liệu đa dạng hơn, bức tranh khác.

Kernel Kaggle `phamphuhoa/bio-s2-h2-freq-audit` (phiên bản 3, 2 GPU T4, chỉ suy luận). Mã: `freq_shortcut_audit.py`, `audit_kernel_main.py`. Số liệu thô: `audit/<mô hình>/audit.json`. Bảng đầy đủ: `RESULTS_table.md`. Hình: `radial_scan.png`, `spectra_s2022.png`.
Hai lần chạy (phiên bản 1 và 3) cho đúng cùng các số của phép đo theo dải, nên phép đo lặp lại được.

## Thiết lập
- Mô hình: FSL và ResNet-18 huấn luyện trên NUAA, checkpoint chọn theo quy tắc của mã, 6 seed (2022, 2025 đến 2029). Tổng 12 mô hình.
- Nguồn: 700 ảnh NUAA test (350 thật, 350 giả). Đích: 137 mẫu Unidata/Axon (75 thật, 62 giả; 20 ma-nơ-canh, 9 in A4, 9 in cắt rời, 24 phát lại).
- **Dữ liệu nguồn là bản dựng lại, không phải bản Detectedface gốc.** Bản NUAA mà nhóm có ID Drive không còn trên máy; mirror công khai trên Kaggle chỉ có ảnh thô. Ảnh mặt được cắt lại bằng MTCNN (khung chặt, màu, resize 256). Kiểm độ khớp: AUC nguồn đủ phổ của 12 mô hình là 0,95 đến 0,997, cùng mức với số cũ của nhóm (khoảng 0,96, `results/nuaa_v2_20261112`). Cách xấp xỉ thứ hai (cắt xám 64×64 rồi phóng) cho ResNet-18 chỉ 0,89 nên không dùng.
- Phép đo 1 (Algorithm 1 của bài báo, gom thành 137 dải): S, k nhỏ nhất để AUC nguồn đạt 0,90, R, A.
- Phép đo 2 (bổ sung, quét theo bán kính |f|): AUC khi chỉ giữ |f| ≤ r hoặc chỉ giữ |f| > r. Không phụ thuộc cách cắt dải, và cho thấy cả hai chiều.

## Kết quả

**Phép đo 1.** Chỉ 2 đến 4 dải trong 137 đã đủ để AUC nguồn đạt 0,90, ở cả hai mô hình.

| | R (tỷ lệ bin) | A (AUC đích, chỉ dải trội) |
|---|---|---|
| FSL, 6 seed | 0,009 | 0,478 |
| ResNet-18, 6 seed | 0,013 | 0,449 |
| FSL trừ ResNet-18 | −0,004 (FSL lớn hơn ở 1/6 seed) | +0,029 (FSL lớn hơn ở 5/6 seed) |

Mọi khoảng tin cậy 95% của A đều chứa 0,5. Bin DC (một bin duy nhất, độ sáng và màu trung bình) xếp đầu ở cả 6 seed của FSL và ở 3/6 seed của ResNet-18. Ở 11/12 mô hình, mọi dải được chọn nằm trong |f| ≤ 23 (trên thang Nyquist 128); ngoại lệ là ResNet-18 seed 2027 (k = 4, có một dải tới |f| = 81).

**Phép đo 2** (trung bình 6 seed, AUC):

| Giữ | Tỷ lệ bin | FSL nguồn | FSL đích | ResNet-18 nguồn | ResNet-18 đích |
|---|---|---|---|---|---|
| đủ phổ | 1 | 0,978 | 0,431 | 0,979 | 0,485 |
| |f| ≤ 8 | 0,3% | 0,985 | 0,517 | 0,983 | 0,482 |
| chỉ DC | 1 bin | 0,577 | 0,361 | 0,818 | 0,388 |
| |f| > 32 | 95% | 0,395 | 0,444 | 0,938 | 0,478 |
| |f| > 64 | 80% | 0,184 | 0,411 | 0,789 | 0,452 |

## Đọc kết quả (so với giả thuyết đã ghi trước trong `PREREG.md`)
1. **H1 (R của FSL > R của ResNet-18): bị bác.** R của FSL lớn hơn ở 1/6 seed, bằng ở 2/6, nhỏ hơn ở 3/6. Cả hai ở mức khoảng 1%, xa mức 30 đến 36% mà bài báo báo cho FSL (Hình 3).
2. **H2 (A của FSL > A của ResNet-18): không được ủng hộ.** FSL cao hơn ở 5/6 seed nhưng chênh lệch +0,03 nằm trong nhiễu, và cả hai A đều sát 0,5.
3. **Trên NUAA, hai mô hình phân biệt thật/giả gần như hoàn toàn bằng tần số rất thấp.** Giữ 0,3% số bin (|f| ≤ 8) cho AUC nguồn 0,985, không thấp hơn đủ phổ (0,978). Tức là ánh sáng, màu, độ tương phản tổng thể, không phải nhiễu mịn.
4. **Không cắt nào chuyển được sang miền đích.** AUC đích nằm trong khoảng 0,36 đến 0,52 với mọi mức cắt, kể cả đủ phổ (0,43 và 0,49). Khớp với kết quả cũ (AUC gộp khác bộ khoảng 0,5).
5. **FSL phụ thuộc vùng tần số thấp nhiều hơn ResNet-18**, trái với hình dung "FSL dùng nhiều dải hơn". Bỏ |f| ≤ 32 (vẫn giữ 95% bin) thì AUC nguồn của FSL rơi xuống 0,395, còn ResNet-18 giữ 0,938. Khi bỏ |f| ≤ 64, FSL xuống 0,184, thấp hơn đoán bừa.

Theo bảng đọc kết quả đã ghi trước, hai hàng đồng thời đúng: "R hai mô hình gần nhau" (đa dạng dữ liệu nguồn quyết định, FSL trên một nguồn không có lợi thế) và "dải trội ở tần số thấp" (mô hình nhìn ánh sáng, màu và chất lượng ảnh).

## Giới hạn (cần nói khi báo cáo)
- **Không kiểm được khẳng định của bài báo.** Bài báo huấn luyện trên ba bộ nguồn OCIM; ở đây chỉ có một nguồn (NUAA, một camera, một loại tấn công). R nhỏ có thể do dữ liệu hẹp chứ không do FSL. Phép thử công bằng cần mô hình huấn luyện trên nguồn đa dạng (E1 của Minh trên SynthASpoof).
- R trong bài báo tính trên từng bin; ở đây tính trên bin của các dải đã chọn (thành phần nhỏ nhất là một bin DC cộng một dải 512 bin), nên không so trực tiếp được từng con số.
- Xóa DC hoặc xóa cả vùng thấp tạo ảnh mà mô hình chưa từng thấy, nên S ở các dải này có thể bị thổi phồng và AUC thấp hơn 0,5 ở thông cao (FSL 0,184) là điểm lạ ngoài miền huấn luyện, không phải thông tin ngược. Phép quét hai chiều giảm nhưng không loại bỏ vấn đề này.
- Dữ liệu nguồn dựng lại (xem trên); tập đích 137 mẫu nên AUC đích có khoảng tin cậy rộng (khoảng ±0,1).
- Chỉ checkpoint theo quy tắc của mã (chọn trên tập test). Chưa chạy checkpoint bước cuối.
- Batch cố định 50; điểm FSL phụ thuộc thành phần batch qua SIM, chưa đo mức ảnh hưởng.

## Hàm ý cho H3 (hướng cải tiến)
- Tín hiệu mà mô hình học nằm ở tần số thấp và toàn cục, không phải chi tiết tần số cao cục bộ. Vì vậy hướng **wavelet (tần số cục bộ) không có chỗ dựa từ kết quả này**.
- Kết quả khớp với giả thuyết "mô hình học đặc trưng ngoại hình của bộ dữ liệu (ánh sáng, màu, chất lượng ảnh) thay vì độ sống": AUC đích dưới 0,5 và ma-nơ-canh bị chấm là "thật" nhiều hơn người thật (AUC 0,095 ở lần cũ).
- Hướng chấm điểm tương đối so với ảnh thật của cùng thiết bị (ảnh đăng ký) nhắm đúng chỗ này, vì nó loại bỏ phần ngoại hình toàn cục chung của thiết bị. Chưa được kiểm ở đây; cần thí nghiệm riêng.
- Việc kiểm tra tiếp có giá trị nhất: chạy lại đúng phép đo này trên mô hình huấn luyện trên SynthASpoof (lane Minh). Nếu R vẫn khoảng 1% thì FSL không giải quyết được đường tắt; nếu R tăng thì đa dạng dữ liệu mới là yếu tố quyết định.

## Bổ sung: cùng phép quét trên giao thức cross-spoof SiW-Mv2 (FSL gốc, 3 seed)
`siw_radial_scan.py`, `siw_radial/`. Dùng 9 checkpoint FSL gốc (V0) có sẵn của giao thức bỏ một loại tấn công (Replay, Paper, Mannequin), 1.050 khung mỗi fold (800 thật, 250 của loại bị bỏ). Ở đây mô hình *có* tách được loại tấn công chưa thấy (AUC 0,89 đến 0,94), khác hẳn NUAA.

| Giữ | Replay | Paper | Mannequin |
|---|---|---|---|
| đủ phổ | 0,885 | 0,942 | 0,929 |
| \|f\| ≤ 8 (0,3% bin) | 0,641 | 0,682 | 0,751 |
| \|f\| ≤ 32 (5%) | 0,791 | 0,931 | 0,879 |
| \|f\| ≤ 64 (20%) | 0,868 | 0,939 | 0,939 |
| \|f\| > 16 | 0,554 | 0,593 | 0,755 |

Đọc (mức chắc chắn vừa, 3 seed, 3 fold): trên SiW, tín hiệu tổng quát hóa **không** dồn vào tần số rất thấp như ở NUAA. Cần tới |f| ≈ 32 đến 64 để lấy lại gần hết AUC, tức dải trung bình, và bỏ hết phần thấp (|f| ≤ 16) làm AUC rơi mạnh (0,55 đến 0,76). Điều này gợi ý đường tắt DC ở NUAA là hệ quả của dữ liệu nghèo (một camera, một kiểu tấn công), chứ không phải bản chất của mô hình.

## Bổ sung: hai phép đo nhanh cho hướng Fourier / neural operator (17/12 khuya, chỉ suy luận)
Cả hai chạy trên dữ liệu và checkpoint sẵn có, mức chắc chắn thấp đến vừa (3 seed, 3 fold, bộ dò tuyến tính rất nhỏ).
1. **Mô hình có phụ thuộc lưới điểm ảnh không** (`resolution_scan.py`, `resolution_scan/`): giảm ảnh rồi phóng lại 256. FSL gốc trên SiW cross-spoof: AUC trung bình 0,919 (gốc), 0,908 (×0,5), 0,875 (×0,25), 0,831 (×0,125); giảm êm, không sập. NUAA sang Unidata/Axon không đổi (quanh 0,46 đến 0,49). Kết luận: **không có bằng chứng** rằng mô hình hỏng vì lưới/độ phân giải, nên "operator bất biến độ phân giải" không phải động cơ tốt.
2. **Hình dạng phổ theo bán kính có đủ không** (`spectral_envelope_probe.py`, `spectral_probe/`): hồi quy logistic trên 64 số (log phổ trung bình theo vành), học trên 13 loại tấn công đã thấy, thử loại bị bỏ. AUC trung bình 0,56 (thô), 0,61 (bỏ độ lợi), 0,59 (bỏ luật 1/f), so với FSL 0,919. Chỉ fold Replay khá (0,67 đến 0,76), Paper và Mannequin quanh 0,5. Kết luận: **đường bao phổ trung bình theo bán kính không đủ**; thông tin tổng quát hóa nằm ở cấu trúc không gian cục bộ ở dải trung bình, không phải ở dạng phổ toàn cục.
