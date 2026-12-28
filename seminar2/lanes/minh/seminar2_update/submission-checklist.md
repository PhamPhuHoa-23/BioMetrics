# Kiểm tra trước khi nộp BioMetrics

| Mốc | Người chốt | Kiểm tra trước khi nộp |
|---|---|---|
| Seminar 2, 31/12 lúc 23:59 | Hòa | Gộp cập nhật kết quả, lấy góp ý thật của TA trên Moodle, ghi tình trạng OCIM, chốt bảng phân công và thử quyền xem kho của TA. |
| Đồ án cuối kỳ, 15/01 lúc 23:59 | Hòa và cả nhóm | Chốt tỷ lệ và chữ ký, kiểm báo cáo và mã nguồn, kiểm video đúng commit, rồi thử mở tệp nén và liên kết trước khi nộp. |

## Seminar 2

Biên dịch lại từ mã đã gộp. Mở bản PDF mới, đếm 4 đến 6 trang nội dung không kể bìa, tài liệu tham khảo và phụ lục. Tìm ô `CHỖ TRỐNG` trong bản PDF và thay bằng góp ý thật cùng cách nhóm đã xử lý. Dùng đúng tên tệp trong [hướng dẫn báo cáo](../../../report/README.md). Chỉ trưởng nhóm nộp.

## Đồ án cuối kỳ

Thống nhất commit chứa mã demo trước khi Quý quay. Hòa và Quý cần thống nhất cách ghi commit đó trong báo cáo và cách xử lý commit chỉ sửa siêu dữ liệu, nếu có. Không quay lại trên một bản mã đã thay đổi mà vẫn dùng mã commit cũ.

Kiểm tra tệp nén có `Report.pdf`, `url.txt` và `Source/` kèm hướng dẫn chạy, hoặc đường dẫn kho mã thay `Source/` theo đề. Thử hướng dẫn từ bản sao sạch. Thử link video bằng tài khoản có cùng quyền xem với giảng viên và TA. Video phải đọc được chữ ở 1080p và chỉ chia sẻ cho người chấm. Không để ảnh sinh trắc, trọng số lớn hoặc khóa API trong tệp nén hay kho. Đối chiếu từng mục với [đề đồ án](../../../../docs/final_project.txt).

### Các ô còn thiếu trong bản PDF cuối kỳ hiện tại

| Vị trí | Điền khi có bằng chứng |
|---|---|
| [Bìa, dòng mã commit](../../../../final/report/main.tex#L113) | Mã commit nhóm đã chốt cho mã demo, đối chiếu với màn hình đầu video. |
| [Phụ lục A.1, bảng phân công](../../../../final/report/appendix.tex#L18) | Chương mỗi người phụ trách và tỷ lệ hoàn thành do nhóm xác nhận. Để từng thành viên kiểm mục của mình và ký trên bản cuối. |
| [Phụ lục A.2, khai báo Gemini](../../../../final/report/appendix.tex#L41) | Thành viên đã dùng Gemini điền phần việc cụ thể. Không khai thay người khác. |
| [Phụ lục A.3, liên kết video](../../../../final/report/appendix.tex#L49) | Link thật sau khi Quý tải lên và người chấm có quyền xem. Dùng cùng link trong `url.txt`. |

Sau khi điền, mở lại PDF và tìm `CẦN BỔ SUNG`, kể cả trong bảng. Chưa đóng gói nếu còn ô chờ xác nhận.
