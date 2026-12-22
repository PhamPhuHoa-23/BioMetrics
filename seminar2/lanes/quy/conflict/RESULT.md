# Kết quả bước đầu: có tần số nào mâu thuẫn giữa SynthASpoof và NUAA không?

Chạy 22/12/2026, 3 seed, A100. Quy tắc: `PREREG.md`; chỗ khác: `DEVIATIONS.md`. Số liệu: `results/`.

## Kết luận theo quy tắc đăng ký trước
**Không kết luận được: thước đo không đạt G0 ở cả 3 seed.** Bộ phân lớp học trên NUAA train phải đạt AUC ≥ 0,90 trên NUAA test, nhưng trên đặc trưng của FSL học gộp chỉ đạt 0,43 / 0,41 / 0,51. Chưa làm phần huấn luyện cải tiến.

G1 và G2 có đạt về mặt con số (tương quan với chỗ hỏng ở Unidata/Axon, mâu thuẫn so với quan trọng: 0,69 / 0,47 / 0,38 so với 0,22 / -0,11 / 0,13; đối chứng âm 0 nhóm). Vì G0 trượt nên **không tính là bằng chứng ủng hộ**.

## Vì sao G0 trượt: mô hình học gộp không nhận ra phiên chụp mới của NUAA
AUC toàn bộ NUAA test và Unidata/Axon (`results/joint_*.json`), checkpoint `final`, bộ chấm chung của nhóm, seed 2022 / 2023 / 2024:

| Học trên cả hai bộ | SynthASpoof test | NUAA test | Unidata/Axon |
|---|---|---|---|
| FSL | ≥ 0,9999 | 0,41 / 0,34 / 0,50 | 0,39 / 0,36 / 0,42 |
| ResNet-18 | ≥ 0,9999 | 0,31 / 0,27 / 0,30 | 0,36 / 0,40 / 0,52 |

- Loss phân lớp lúc học xuống gần 0 trên cả hai bộ, nhưng ở phiên chụp 03, 6 trên 9 người thật bị gọi là giả gần như toàn bộ (xem ở seed 2023 và 2024).
- Không phải lỗi của `probe.py`: bộ chấm chung, viết độc lập, cho cùng hiện tượng.
- Lượt cũ của nhóm chỉ học NUAA đạt HTER bước cuối 12-14% ở cùng ba seed của FSL (`results/nuaa_seeds_20261113`). Lượt đó khác mã huấn luyện, nên **chưa biết** lỗi do trộn hai bộ hay do cách huấn luyện ở đây.
- Thêm NUAA không làm Unidata/Axon tốt lên (FSL chỉ học Synth, cùng cách đo: 0,35 / 0,44 / 0,41).

## Thăm dò (nhìn sau khi có số, không phải bằng chứng)
- Giữ đặc trưng **chỉ học SynthASpoof** rồi học thêm một lớp tuyến tính trên NUAA train thì NUAA test đạt 0,93 / 0,96 / 0,91 (ResNet-18) và 0,85 / 0,70 / 0,84 (FSL). Cho NUAA vào học cả mạng thì còn 0,41-0,51. Thông tin cần thiết có sẵn; việc học gộp làm mất nó.
- Cách tính một lượt backward **không** thay được cách bỏ từng nhóm trên mạng thật: tương quan của FSL học gộp là 0,55 / 0,11 / 0,96 trên Synth và khoảng 0 trên NUAA. Bản cải tiến không thể dựa vào cách tính rẻ này.

## Bước phân biệt tiếp theo (chưa chạy)
Chỉ học NUAA bằng đúng mã này, 3 seed. Nếu cũng hỏng: lỗi ở cách huấn luyện, sửa rồi đo lại. Nếu tốt: việc trộn domain làm hỏng FSL, và đó là điểm yếu của phương pháp để nhắm vào.

Checkpoint (12 file `final` và `best`) và điểm từng ảnh ở máy Quý, `BioMetrics/.work/conflict`, không đưa lên git.
