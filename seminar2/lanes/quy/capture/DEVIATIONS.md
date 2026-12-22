# Khác với PREREG.md (viết 22/12/2026, trước khi có kết quả nào của nghiên cứu)

`PREREG.md` giữ nguyên (SHA-256 `77bcc3a5a2e6a39c807748ea1805fc29a7c1aad2f2bc948d2524219855a68e64`).

1. **Đổi máy.** Chạy trên GPU A100 của Google Cloud (`run_vm.py`) thay cho T4 của Kaggle, để nhanh hơn. Lý do không liên quan kết quả: lúc đổi mới chỉ đo tốc độ. Mọi nhánh, kể cả mốc `fsl_official` và `erm`, đều học lại trên cùng máy, cùng môi trường, nên phép so giữa các nhánh không bị lẫn khác biệt phần cứng. So với số E1 (T4) thì có lẫn.
2. **Số học.** PyTorch mặc định tính tích chập ở TF32 trên A100, T4 không có TF32. Mã huấn luyện không đổi.
3. **Chia theo seed.** Google Cloud hết máy nhiều GPU, nên mỗi seed chạy trên một máy 1 x A100 riêng, cùng loại và cùng môi trường. Mọi nhánh của một seed ở cùng một máy. Chẩn đoán cũng chia theo seed (`merge_diag.py` gộp lại); mẫu ảnh và đối chứng cài sẵn dùng cùng seed ngẫu nhiên ở mọi phần. Các quy tắc trong `verdict.py` không đổi.
4. **Giữ mọi checkpoint** (`final` và `best`) để phân tích tiếp. Phân tích thêm ngoài PREREG phải ghi là thăm dò.
5. **Lưu sẵn khung hình video đánh giá** (`framecache.py`) để mỗi lượt khỏi giải mã lại. Lưu nguyên từng điểm ảnh; script tự giải mã lại 1/10 số video và so từng điểm ảnh trước khi dùng.
