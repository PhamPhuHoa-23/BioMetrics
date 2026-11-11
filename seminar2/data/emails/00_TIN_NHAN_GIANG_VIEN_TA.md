# Gửi giảng viên và TA trước tiên

Thứ tự nên làm:
1. **Hỏi TA trước** (tin nhắn A): khoa hoặc phòng lab có thể đã có sẵn bản OCIM được cấp phép. Nếu có thì không cần xin lại, nhanh nhất.
2. Nếu chưa có: **nhờ giảng viên ký và gửi** (tin nhắn B), kèm các file `01_` đến `04_` trong thư mục này (mỗi file là một thư tiếng Anh đã điền sẵn, giảng viên chỉ thay tên, chức danh, email, link trang cá nhân).
3. HQ-WMCA (`05_`) chỉ cần nếu nhóm thử đề xuất ở TC5.

## Tin nhắn A: hỏi TA

> Em chào anh/chị, em là Đào Sỹ Duy Minh (23122041), nhóm 01 môn Sinh trắc học. Seminar 2 nhóm em chạy lại bài Cao & Ma (WACV 2025) trên giao thức OCIM, cần 4 bộ dữ liệu OULU-NPU, CASIA-FASD, Replay-Attack và MSU-MFSD. Cả 4 bộ đều phải có giảng viên biên chế ký thỏa thuận mới được tải. Anh/chị cho em hỏi khoa hoặc lab đã có sẵn bản được cấp phép của các bộ này chưa, nếu có thì nhóm em xin dùng nội bộ theo đúng điều khoản ạ. Nếu chưa, anh/chị cho em xin ý kiến nên nhờ thầy/cô nào ký. Mã nguồn và quy trình chạy nhóm em đã chuẩn bị xong, chỉ còn thiếu dữ liệu. Em cảm ơn anh/chị.

## Tin nhắn B: nhờ giảng viên ký

> Em chào thầy/cô, em là Đào Sỹ Duy Minh (23122041), nhóm 01 môn Sinh trắc học. Seminar 2 yêu cầu nhóm chạy lại bài Cao & Ma (WACV 2025) trên giao thức OCIM. Bốn bộ dữ liệu cần dùng (OULU-NPU, CASIA-FASD, Replay-Attack, MSU-MFSD) đều yêu cầu một giảng viên có biên chế ký thỏa thuận sử dụng và gửi từ email trường; sinh viên không được ký thay.
>
> Nhóm đã chuẩn bị sẵn cho mỗi bộ một thư tiếng Anh đã điền nội dung, đường dẫn trang xin dữ liệu và cách nộp (đính kèm). Thầy/cô chỉ cần điền tên, chức danh, email trường, ký thỏa thuận và gửi. Dữ liệu chỉ dùng cho môn học, lưu riêng tư, không chia sẻ lại và xóa sau khi kết thúc môn.
>
> Nếu thầy/cô đồng ý, nhóm em có thể in sẵn các bản thỏa thuận để thầy/cô ký. Em cảm ơn thầy/cô.

## Sau khi nhận được dữ liệu

Báo lại trong nhóm, rồi làm theo mục "Chạy thật" trong `seminar2/README.md`: chạy `prepare_ocim.py` cho từng bộ, tạo một Kaggle dataset **riêng tư** (không công khai, vì giấy phép cấm phát tán lại), chạy 4 giao thức.
