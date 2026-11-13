# Kiểm tra khác bộ dữ liệu: FSL học trên NUAA, thử trên mẫu Unidata và Axon (2026-11-12)

> Lần thử đầu, chỉ checkpoint FSL seed 2022. Số chính thức (6 seed, có ResNet-18): `../crossdata_allseeds_20261113/RESULTS.md`.

Kernel `daosyduyminh/biometrics-s2-crossdata` (CPU, chỉ suy luận). Checkpoint: FSL seed 2022 huấn luyện trên NUAA
(`../nuaa_20261111/`). Dữ liệu thử: 5 bộ mẫu do chính chủ sở hữu đăng trên Kaggle, giấy phép phi thương mại
(`../../data/PUBLIC_ALTERNATIVES.md`); không phát tán lại dữ liệu, chỉ báo số liệu.
Tiền xử lý như phụ lục bài báo: MTCNN, khuôn mặt lớn nhất, phóng khung 1,3 lần, 256×256. Video: 8 khung cách đều,
điểm = trung bình các khung có mặt. Mọi mẫu đều dò được mặt (`no_face` rỗng). Số liệu thô: `crossdata_results.json`.

| Nhóm mẫu | Số mẫu | Điểm giả trung bình | AUC so với người thật | APCER @0,057 | APCER @0,5 |
|---|---|---|---|---|---|
| Ảnh in A4 (cùng loại tấn công với NUAA) | 9 video | 0,536 | **0,901** | 22,2% | 44,4% |
| Ảnh in cắt rời | 9 video | 0,123 | 0,689 | 55,6% | 100% |
| Phát lại qua màn hình | 24 video | 0,286 | 0,615 | 50,0% | 75,0% |
| Mặt ma-nơ-canh 3D | 20 ảnh | 0,0002 | **0,077** | **100%** | **100%** |
| **Gộp mọi tấn công** | 62 | | **0,494** | 62,9% | 82,3% |
| Người thật (BPCER) | 75 (selfie + video, nhiều điện thoại) | 0,083 | | 22,7% bị chặn nhầm | 6,7% |

APCER: tỷ lệ mẫu giả bị nhận là thật (theo từng loại vật giả, ISO/IEC 30107-3). BPCER: tỷ lệ người thật bị chặn.
Ngưỡng 0,057 là điểm EER trên tập train NUAA; 0,5 là mặc định.

## Khoảng tin cậy (bootstrap)

`bootstrap_ci.json`: lấy mẫu lại có hoàn lại 2.000 lần, riêng tập thật và tập giả, seed 0; khoảng phân vị 95%.

| Nhóm | AUC | Khoảng tin cậy 95% |
|---|---|---|
| Ảnh in A4 | 0,901 | 0,81 đến 0,97 |
| Ảnh in cắt rời | 0,689 | 0,52 đến 0,84 |
| Phát lại qua màn hình | 0,615 | 0,46 đến 0,76 |
| Mặt ma-nơ-canh 3D | 0,077 | 0,03 đến 0,14 |
| Gộp mọi tấn công | 0,494 | 0,39 đến 0,60 |

Dù mẫu nhỏ, ba kết luận đứng vững: AUC gộp không phân biệt được với đoán bừa (khoảng chứa 0,5); ma-nơ-canh nằm
hẳn dưới 0,5; ảnh in A4 nằm hẳn trên 0,5.

## Đọc kết quả

- **Trên NUAA AUC 97,34%, sang dữ liệu khác chỉ còn 49,4% khi gộp mọi tấn công**, tức ngang đoán ngẫu nhiên. Mô hình học
  được đặc điểm của ảnh in NUAA, không học được khái niệm "mặt giả" chung.
- **Theo từng loại vật giả, bức tranh khác hẳn con số gộp:** ảnh in A4, cùng họ tấn công với NUAA, vẫn nhận ra khá tốt
  (AUC 0,90); phát lại qua màn hình và ảnh cắt rời yếu (0,62 và 0,69); **mặt ma-nơ-canh 3D lọt qua 100%**, điểm còn
  "thật" hơn cả người thật (AUC 0,08). Đây đúng là cảnh báo của chương 20: một con số gộp có thể che đi một loại vật
  giả vượt qua hoàn toàn; và đúng câu hỏi còn bỏ ngỏ ở cuối chương: phương pháp phản ứng thế nào trước tấn công chưa gặp.
- Người thật cũng bị ảnh hưởng: ở ngưỡng chọn trên NUAA, 22,7% người thật bị chặn nhầm, vì camera điện thoại khác hẳn camera
  của NUAA. Ngưỡng chọn trên một bộ dữ liệu không mang sang bộ khác được.
- Kết luận này phù hợp với chính lập luận của bài báo (tổng quát hóa giữa các miền là vấn đề trung tâm) và giải thích vì sao
  bài báo huấn luyện trên ba bộ nguồn rồi thử trên bộ thứ tư; huấn luyện trên một bộ nhỏ như NUAA không đủ.

## Giới hạn

- AUC gộp 0,494 lẫn hai thay đổi cùng lúc: camera và bối cảnh khác (điện thoại thay cho webcam NUAA) và loại tấn công
  mới (phát lại, ma-nơ-canh). Thí nghiệm này không tách được hai nguyên nhân; riêng ảnh in A4 (cùng loại tấn công, khác
  camera) còn AUC 0,90, gợi ý phần lớn sụt giảm đến từ loại tấn công mới.

- Mẫu nhỏ: 9 video mỗi loại ảnh in, 24 video phát lại, 20 ảnh ma-nơ-canh. Con số mang tính chỉ dẫn; khoảng tin cậy rộng.
- Ma-nơ-canh là ảnh tĩnh, chụp khác bối cảnh với ảnh người thật (studio, nền trơn), nên một phần chênh lệch có thể do bối cảnh.
- Chỉ một checkpoint (seed 2022), chọn bằng tập test NUAA theo quy tắc của mã gốc.
- Không có baseline ResNet-18 ở thí nghiệm này (checkpoint ResNet-18 không được lưu ở lần chạy NUAA v1).
