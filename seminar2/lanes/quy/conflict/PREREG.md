# Đăng ký trước: bước đầu của đề xuất "che tần số mâu thuẫn"

Quý, 22/12/2026. Viết và push **trước** khi có số. Ý tưởng: `PROPOSAL.md`. Bước này chỉ hỏi hai câu, chưa có phần cải tiến.

**Câu 1.** Mô hình học trên SynthASpoof + NUAA có dựa vào nhóm tần số nào giúp ở domain này mà đẩy sai ở domain kia không?
**Câu 2.** Độ mâu thuẫn có chỉ ra chỗ hỏng ở domain đích tốt hơn độ quan trọng (Thuật toán 1 của bài báo) không?

## Sửa so với PROPOSAL.md
Mô hình học gộp tự khớp cả hai domain, nên nhìn đầu ra của nó thì gần như chắc chắn không thấy mâu thuẫn. Vì vậy đo chéo: đóng băng đặc trưng, học hai bộ phân lớp tuyến tính ("critic"), mỗi bộ **chỉ học một domain**, rồi chấm trên domain kia.

## Huấn luyện
`fsl_official` và `erm` (ResNet-18), seed 2022-2024, 4.000 bước, batch 40 = 10 thật Synth + 10 thật NUAA + 10 giả Synth + 10 giả NUAA. NUAA chỉ dùng danh sách train chính thức (phiên 01-02). Còn lại như E1. Dùng checkpoint `final`. So với checkpoint chỉ học Synth của `../capture`.

## Cách đo
- Ảnh đo: 400 thật + 400 giả từ Synth test và từ NUAA test (phiên 03). Critic học trên ảnh train, cùng số lượng.
- 52 nhóm: 16 vành đơn và 36 đoạn vành liên tiếp (theo cặp vành). Không đụng DC.
- D(g) = phần khoảng cách thật/giả do nhóm g đóng góp: hiệu margin trước và sau khi bỏ g khỏi **ảnh**, trung bình ở giả trừ trung bình ở thật. D > 0 là giúp, D < 0 là đẩy sai.
- **g mâu thuẫn** khi, với cùng một critic: ở nhà D > 0, ở domain kia D < 0; cả hai khoảng tin cậy 99% (bootstrap theo người) không chứa 0; mỗi bên ≥ 5% khoảng cách thật/giả ở nhà của critic; dấu ở domain kia giống nhau trên cả hai nửa số người.
- Câu 2: trên 52 nhóm, tương quan Spearman với mức gây hại trên Unidata/Axon (−D của đầu ra thật của mô hình), một lần cho độ mâu thuẫn, một lần cho mức tăng loss của Thuật toán 1.

## Neo
- Tự kiểm có đáp án: cài vành 5 là dấu giả ở domain này và dấu thật ở domain kia, vành 12 là dấu giả ở cả hai. Phải báo đúng vành 5, không báo vành 12. Khi vành 5 cùng nghĩa ở cả hai thì không được báo gì.
- Đối chứng âm trên dữ liệu thật: chia Synth thành hai nửa, coi như hai domain.

## Quy tắc (tính cho `joint_fsl_official`, bằng `verdict.py`)
| | Điều kiện |
|---|---|
| G0, thước đo dùng được | critic Synth có AUC ≥ 0,95 ở nhà, critic NUAA ≥ 0,90 ở nhà; đối chứng âm báo ≤ 1 nhóm; ở cả 3 seed |
| G1, có mâu thuẫn | cùng một nhóm, cùng chiều, mâu thuẫn ở ≥ 2/3 seed |
| G2, mâu thuẫn hơn quan trọng | tương quan của mâu thuẫn lớn hơn của quan trọng ở 3/3 seed, và trung bình > 0 |

G0 trượt: không kết luận. G1 trượt: không có gì để sửa, dừng. G1 đạt mà G2 trượt: ý tưởng sai theo tiêu chí trong `PROPOSAL.md`, dừng. Đạt cả ba: đăng ký tiếp phần huấn luyện cải tiến. Không đổi ngưỡng, nhóm hay seed sau khi xem số.

Báo thêm, không dùng để quyết: AUC Unidata/Axon của mô hình học gộp so với chỉ học Synth; cách tính bằng một lượt backward có khớp cách bỏ từng nhóm không (cần cho bước huấn luyện).

## Giới hạn biết trước
NUAA test chỉ có 9 người thật, 3 người đã có ảnh thật trong train. Unidata/Axon có 137 mẫu và đã được nhóm xem nhiều lần. 52 nhóm chồng lấn nhau nên tương quan không có p-value. Bỏ vành thấp làm ảnh lạ hẳn đi.
