# Đề xuất: che tần số mâu thuẫn giữa các domain, không che tần số quan trọng

Quý, 22/12/2026. Đây là **đề xuất, chưa có kết quả**: chưa viết mã, chưa huấn luyện lượt nào cho phần này.

## Vấn đề của phương pháp
Thuật toán 1 của bài báo bỏ một tần số và gọi nó là shortcut nếu loss tăng nhiều. DFM che dải làm loss tăng nhiều nhất. Phép đo này cho biết mô hình **dựa vào** tần số nào, không cho biết dựa vào đó là **sai**. Dấu vết giả mạo thật cũng làm loss tăng khi bị bỏ.

Hình 3 của bài báo cho rằng dùng ít tần số thì kém tổng quát. Xét ba phương pháp cũ, 2 trên 4 cột cho thứ tự ngược:

| Domain đích | Dùng ít tần số nhất | Dùng nhiều hơn |
|---|---|---|
| C | SSAN 4%, AUC 63 | SA-FAS 13%, 58; SSDG 12%, 56 |
| M | SSDG 10%, AUC 85 | SA-FAS 14%, 81; SSAN 18%, 71 |

Hai cột còn lại (I, O) đúng như bài báo nói và FSL cao nhất ở cả bốn cột, nên đây chỉ là dấu hiệu.

## Bằng chứng trên dữ liệu của nhóm
FSL học trên SynthASpoof, seed 2022 / 2023 / 2024. Nguồn: `../capture/results/diag_base.json`, chèn kiểu `energy`, mọi dải.

| Thao tác | Mặt thật bị gọi là giả |
|---|---|
| Mặt thật SynthASpoof, để nguyên | 0 / 0 / 0% |
| Ghép vào nó năng lượng dải tần của người thật NUAA | 78 / 70 / 72% |
| Đối chứng: ghép từ mặt thật SynthASpoof khác | 4-14% |
| Người thật NUAA, che bất kỳ dải nào trong 8 dải DFM | 100 / 100 / 100% |

Phổ của người thật ở NUAA là dấu hiệu "giả" với mô hình học SynthASpoof. Các số này được đọc lại **sau khi** đã có kết quả, nên là thăm dò.

Bằng chứng ngược: ghép năng lượng của mặt thật SynthASpoof vào ảnh NUAA vẫn để 99,5-100% bị gọi là giả. Năng lượng dải tần chỉ là một phần nguyên nhân.

## Giả thuyết và cách sửa DFM
Shortcut là nhóm tần số giúp phân lớp ở domain này nhưng đẩy về sai lớp ở domain kia. Học chung SynthASpoof và NUAA (tập train chính thức), rồi:
1. Đo có dấu, theo từng domain, mỗi tần số của **ảnh** đẩy về đúng hay sai lớp.
2. Chọn **nhóm** tần số mâu thuẫn. Phải theo nhóm: với ảnh nén JPEG 75, từng vành riêng lật 0-3%, vành 1-6 gộp lại lật 82-98%.
3. Che nhóm đó khi huấn luyện. Suy luận không đổi.

## Cách kiểm
Mọi cấu hình học trên cùng hai bộ, chấm trên Unidata/Axon: ResNet-18; FSL gốc; che tần số ảnh **quan trọng nhất**; che tần số **mâu thuẫn**. Giả thuyết sai nếu cấu hình cuối không hơn cả ba. Bước đầu chỉ huấn luyện FSL gốc trên hai bộ gộp và xem có tần số mâu thuẫn không; không có thì dừng.

## Giới hạn
- Unidata/Axon chỉ có 137 mẫu, khoảng tin cậy AUC cỡ ±0,10: chỉ thấy được cải thiện lớn.
- Hai domain nguồn là ít để tách mâu thuẫn thật khỏi khác biệt ngẫu nhiên. Shortcut giống nhau ở mọi domain nguồn thì không phát hiện được.
- Độ mới mới tìm nhanh. AdvFrequency (NeurIPS 2024, arXiv 2410.16146) đã triệt tần số mà mô hình phụ thuộc nhiều. Fishr (2109.02934), SAND-mask (2106.02266) và GAC-FAS (2402.18817) đã dùng sự nhất quán gradient giữa các domain.

Hướng `../colour/` (màu thô hơn độ sáng) đã bỏ, không có kết quả: nó giải thích lỗi bằng dữ liệu, không nhắm vào phương pháp.
