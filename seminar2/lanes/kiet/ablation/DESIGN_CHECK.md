# Kiểm thiết kế K3 trước khi chạy full (Kiệt, 18/12/2026)

Ghi chú này viết cho Hòa, để quyết định có chạy K3 hay không và chạy theo cách nào. Chưa có lượt K3 nào chạy; mọi điều dưới đây chỉ dựa trên smoke 200 bước của lane Kiệt, bảng 24 lượt thăm dò của Nguyên (`seminar2/lanes/nguyen/synthaspoof_reference/`) và một mô phỏng.

## Kết luận ngắn

Nếu chạy K3 đúng như PREREG hiện tại (3 seed, chỉ số chính là AUC gộp trên Unidata/Axon), kết quả gần như chắc chắn là "không thấy khác biệt" ở cả bốn thành phần, và quy tắc quyết định có thể báo khác biệt giả trên NUAA. Mình đề nghị sửa PREREG trước khi chạy: đổi quy tắc quyết định sang khoảng tin cậy t ghép cặp theo seed, và chỉ chạy dài nếu nhóm chấp nhận một bảng cắt bỏ mà kết quả chính nhiều khả năng là không phát hiện khác biệt, hoặc tăng lên 5 seed cho các cấu hình rẻ.

## 1. Ba cấu hình K3 đã có bản thăm dò, và kết quả đều không tách được

Bảng của Nguyên chạy 4.000 bước, 3 seed, trên bản tự cài `fsl_core` (không phải mã gốc). Trong đó có đúng các phép cắt bỏ của K3: tắt mất mát tần số, tắt DFM, tắt SIM. AUC Unidata/Axon của mọi cấu hình nằm trong khoảng 0,385 đến 0,429, tức là dưới mức đoán ngẫu nhiên 0,5. Mô hình chấm khuôn mặt thật ở camera mới là "giả" nhiều hơn chính ảnh giả. Cả 13 phép so sánh ghép cặp của Nguyên có khoảng tin cậy chứa 0. Trong miền SynthASpoof, cả 8 cấu hình đều đạt AUC từ 0,9999 trở lên.

K3 chạy trên mã gốc nên vẫn có giá trị riêng cho ý chấm C2 (phân tích điều gì xảy ra khi bỏ từng thành phần của mã tác giả). Nhưng nhóm nên biết trước rằng bảng K3 nhiều khả năng giống bảng của Nguyên.

## 2. Với 3 seed, chỉ thấy được chênh lệch AUC từ khoảng 0,14 trở lên

Ở 7/8 cấu hình của Nguyên, độ lệch chuẩn AUC Unidata/Axon giữa 3 seed khoảng 0,04 (riêng tắt mất mát tần số là 0,12). Nếu hai cấu hình dao động độc lập theo seed, hiệu số của mỗi seed lệch khoảng 0,04 × √2 ≈ 0,057. Khoảng tin cậy t ghép cặp 95 % trên n seed có nửa độ rộng t(n−1) × 0,057 / √n:

| Số seed | Nửa độ rộng khoảng tin cậy (AUC) |
|---|---|
| 3 | 4,30 × 0,057 / 1,73 ≈ 0,14 |
| 5 | 2,78 × 0,057 / 2,24 ≈ 0,07 |
| 10 | 2,26 × 0,057 / 3,16 ≈ 0,04 |

Chênh lệch lớn nhất giữa các cấu hình của Nguyên là khoảng 0,04. Muốn thấy chênh cỡ đó phải cần khoảng 10 seed mỗi cấu hình. Đây là ước lượng thô: nó dùng độ lệch chuẩn từ bản tự cài, và giả định hai nhánh không tương quan theo seed.

## 3. Quy tắc quyết định hiện tại báo sai trên NUAA

PREREG dùng khoảng tin cậy bootstrap hai tầng: lấy lại seed, rồi lấy lại ảnh. Cách này đúng khi tập đánh giá nhỏ, vì nhiễu theo ảnh làm khoảng rộng ra. Trên NUAA (9.123 ảnh), nhiễu theo ảnh gần như bằng 0, nên khoảng tin cậy chỉ còn phản ánh việc lấy lại 3 seed có hoàn lại. Với 3 seed, khoảng này loại 0 mỗi khi cả 3 hiệu số cùng dấu. Khi hai cấu hình thật ra như nhau, việc đó xảy ra với xác suất 2 × (1/2)³ = 25 %, không phải 5 %. Với 4 phép so sánh, xác suất có ít nhất một kết luận giả là khoảng 1 − 0,75⁴ ≈ 68 %.

Smoke đã cho thấy hiện tượng này. Chỉ với 1 seed, công cụ tổng hợp báo "bỏ SIM giúp tăng AUC NUAA 0,26" với khoảng tin cậy [0,24; 0,28], trong khi AUC NUAA của 5 cấu hình smoke dao động từ 0,25 đến 0,61, tức là phần lớn là nhiễu theo lượt chạy.

Mô phỏng xác nhận con số này. Mình cho hai nhánh lấy từ cùng một phân phối (bỏ thành phần không đổi gì), mỗi nhánh 3 seed, độ lệch AUC giữa các seed khoảng 0,03 đến 0,05 như dữ liệu thật, lặp 200 lần, rồi đếm số lần mỗi quy tắc báo khác biệt (mức danh nghĩa là 5 %):

| Tập đánh giá | Bootstrap hai tầng (PREREG hiện tại) | Khoảng t theo seed | Cả hai cùng loại 0 |
|---|---|---|---|
| Cỡ Unidata/Axon (75 thật, 62 giả) | 1 % | 6 % | 1 % |
| Cỡ NUAA (3.362 thật, 5.761 giả) | 29 % | 4 % | 4 % |

Trên tập nhỏ, bootstrap hai tầng lại quá thận trọng (1 %), nghĩa là khó thấy khác biệt thật. Trên tập lớn, nó báo sai gần một lần trong ba. Quy tắc "cả hai cùng loại 0" giữ được mức sai ở cả hai cỡ tập. Mô phỏng dùng đúng cách lấy mẫu của hàm dùng chung, và khoảng tin cậy của bản nhanh trùng hàm gốc đến 3 chữ số trên một ca kiểm (`null_sim.py`, kết quả ở `null_sim_result.txt`, chạy khoảng 9 phút trên CPU laptop).

## 4. Hai lỗi nhỏ đã sửa trong công cụ tổng hợp của lane

Script dùng chung `seminar2/eval/aggregate_runs.py` ghép điểm giữa các lượt theo vị trí trong danh sách, chỉ kiểm độ dài. Danh sách Unidata/Axon lấy bằng `glob`, mà thứ tự `glob` không được bảo đảm giống nhau giữa hai kernel Kaggle; nếu thứ tự lệch, phép ghép cặp so hai ảnh khác nhau mà không báo lỗi. Script này cũng chưa nhận NUAA. Mình không sửa tệp dùng chung, mà viết `aggregate_k3.py` trong lane: ghép theo khóa (nguồn, loại tấn công, mã người, tên tệp), có NUAA, và tách Unidata/Axon theo định dạng (chỉ ảnh, chỉ video) vì Nguyên thấy video người thật luôn bị chấm giả hơn ảnh selfie. Cùng một người có thể có tên tệp trùng ở hai thư mục tấn công (in cắt rời và in A4), nên loại tấn công phải nằm trong khóa. Test: `test_aggregate_k3.py`, 5/5 đạt, có test xáo thứ tự mẫu cho kết quả y hệt. Đã chạy thử trên 4 lượt smoke.

## 5. Đề nghị cho Hòa

Mình đề nghị ghi thêm một Amendment vào PREREG trước khi chạy, gồm ba điểm. Thứ nhất, chỉ kết luận "bỏ thành phần làm tăng" hay "làm giảm" khi cả hai khoảng tin cậy cùng loại 0: khoảng t ghép cặp theo seed (bậc tự do n−1, bắt nhiễu giữa các lượt chạy) và bootstrap hai tầng hiện có (bắt thêm nhiễu theo ảnh, quan trọng trên tập 137 mẫu). Khoảng t một mình chưa đủ, vì mọi seed được chấm trên cùng một tập ảnh nên nó không thấy nhiễu theo ảnh. Thứ hai, báo cáo song song AUC NUAA (một định dạng, 9.123 ảnh) và Unidata/Axon tách theo định dạng. Thứ ba, ghi trước rằng 3 seed chỉ thấy được chênh lệch từ khoảng 0,14 AUC, để kết quả "không thấy khác biệt" được đọc đúng.

Về số lượt, có ba lựa chọn, Hòa chọn:

| Lựa chọn | Số lượt | GPU ước tính | Thấy được chênh từ |
|---|---|---|---|
| A. Giữ 5 cấu hình × 3 seed | 15 | 12 đến 20 giờ | ≈ 0,14 AUC |
| B. 5 cấu hình × 5 seed | 25 | 20 đến 33 giờ | ≈ 0,07 AUC |
| C. Không chạy K3, báo cáo bảng của Nguyên kèm nhận xét mã gốc | 0 | 0 | không áp dụng |

Quota ngày 17/12 còn khoảng 195 giờ RTX và 138 giờ T4, reset 19/12, nên cả A và B đều vừa. Mình nghiêng về B nếu nhóm muốn bảng cắt bỏ trên mã gốc có ý nghĩa, và về A nếu chỉ cần đủ ý chấm C2.
