# H1. Ghi chú đọc mã gốc UniDefense (commit 6213c4e)

Số dòng và tệp lấy từ `seminar2/lanes/minh/code_mapping_check.md` (M1), đã đối chiếu với mã. Ba câu hỏi của "xong khi":

**DFM (che tần số động) làm gì.** `model/modules.py:generate_disc` (29-35) tạo 8 mặt nạ vòng tần số trên lưới 16x16; `FSL.discs` (`fsl.py:99-106`) giữ chúng. `FSL.mc_mask` (198-241) chọn ngẫu nhiên 3 vòng (`np.random.choice(8, 3, replace=False)`, dòng 208) ở chế độ `eval` và `no_grad`, đo vòng nào làm cross-entropy tăng nhiều nhất, rồi `FSL.forward` (327-335) che vòng đó với xác suất 0,5. Số đo độ phủ: 8 vòng chỉ che 142/256 ô, 113 ô vòng ngoài không bao giờ bị che (`lanes/minh/dfm_coverage/coverage.json`).

**SIM chạy trên tensor nào.** `attention_corr` (`fsl.py:243-259`) nội suy đặc trưng về 16x16, lấy `rfft2` và dùng phần thực cộng phần ảo (512 kênh), lấy biên độ, trung bình theo không gian, `softmax`, chia cho giá trị lớn nhất của cả tensor (dòng 256), trả `1 - style_resi`. Phép chia theo cả tensor là chỗ khiến điểm phụ thuộc kích thước batch (câu hỏi của Q3, chưa đo).

**Tổng mất mát.** `engine/abstract_engine.py:412-415`: CE + 0,1 x ST (bộ ba lề mềm) + 1,0 x FR_real + 1,0 x FR_fake; hệ số lấy từ `config_template/ocim/model_fsl.yml:15-16`. FR là hiệu l1 phổ biên độ trên mảnh 16x16 nhân (1+W) (`fsl.py:310-325`).

**Đọc nhanh các tệp còn lại.** `loss/triplet_loss.py` dùng bản `ori_triplet` (không phải bản có lề cố định); `engine/ocim_engine.py` chia 60 ảnh/bước = 3 miền x 2 (thật/giả) x 10 và gom điểm theo thư mục video. Điểm chưa kiểm: H2 (thuật toán 1 đường tắt tần số) và H3 (hướng cải tiến) cần checkpoint và chạy suy luận, chưa làm.
