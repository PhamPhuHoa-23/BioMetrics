# Lời thuyết minh video Q5 (đọc bằng make_audio.py)

Mỗi đoạn bắt đầu bằng `## <khóa>`; khóa trùng tên cảnh trong timeline.json mà assemble.sh dùng.
`{tên}` là số lấy từ chính lượt chạy trong video (values.json, do fill_values.py điền); đoạn nào còn `{...}` chưa có
số thì make_audio.py dừng, không đọc số đoán. Dòng bắt đầu bằng `>` là ghi chú, không đọc.

## S0
Nhóm 01, môn Sinh trắc học. Video này tái lập bài báo của Cao và Ma ở hội nghị WACV 2025, về chống giả mạo khuôn mặt. Các lệnh trong video chạy trên kho mã của nhóm ở commit đang hiện trên màn hình, cộng thêm vài script trong phần việc của Quý chưa đưa lên kho, trên một máy Kaggle có GPU.

## S1
Bài toán là chống giả mạo khuôn mặt: trước khi nhận diện, hệ thống phải biết người trước camera là người thật, hay chỉ là ảnh in hoặc video phát lại. Mô hình thường học một lối tắt: nó dựa vào dấu vết tần số của máy in hay màn hình trong bộ huấn luyện, nên đổi sang camera khác là hỏng. Bài báo đề xuất mô hình FSL, gồm hai khối gắn vào ResNet-18. Khối thứ nhất là Dynamic Frequency Masking, gọi tắt là DFM: nó che ngẫu nhiên một dải tần số của đặc trưng, để mô hình không dựa vào một dải duy nhất. Khối thứ hai là Style Inhibited Modulation, gọi tắt là SIM: nó giảm bớt các thành phần mang phong cách của ảnh, như màu và độ sáng.

> Hai đoạn giải thích kỹ (thêm 22/12/2026). render.sh chèn S1_dfm vào sau câu nói về DFM trong S1, S1_sim vào cuối S1.
> Tổng cảnh 1 phải dưới 1 phút (đề).

## S1_dfm
Khi huấn luyện, đặc trưng được biến đổi Fourier sang miền tần số. Mô hình thử ba vòng tần số chọn ngẫu nhiên, giữ vòng làm mất mát tăng nhiều nhất, xoá vòng đó, rồi biến đổi ngược lại.

## S1_sim
Khối này so phổ đặc trưng ở nhánh mã hoá ảnh màu với nhánh dựng lại ảnh xám. Kênh nào lệch nhiều thì mang nhiều phong cách, nên nhận trọng số nhỏ hơn.

## S2
Máy chạy có GPU Tesla T4, cấu hình như trên màn hình. Nhóm cài theo đúng README: lấy mã gốc của tác giả ở commit 6213c4e, rồi áp bốn bản vá tương thích. Các bản vá chỉ sửa lỗi môi trường, như hàm next của Python 3 hay cách torchrun truyền rank, không đổi thuật toán. Sau đó cài thư viện và chạy bộ kiểm thử tự động: {n_pass} bài kiểm thử đều đạt.

## S3a
Thực nghiệm chính chạy mã gốc của tác giả, không sửa thuật toán. Nhóm chuyển bộ NUAA sang định dạng mã gốc đọc được: tập train chính thức vào vị trí train, tập test chính thức vào vị trí test. Đây là lệnh huấn luyện của chính tác giả, ba nghìn bước, seed 2022. Phần huấn luyện mất {nuaa_min} phút nên được tua nhanh, thời gian bỏ qua ghi ở góc trên. Ở bước được mã chọn, mô hình đạt AUC {nuaa_auc} và HTER {nuaa_hter} phần trăm trên tập test NUAA.

## S3b
Thực nghiệm thứ hai là E1 trên SynthASpoof, bộ ảnh khuôn mặt tổng hợp, với cùng mô hình FSL của tác giả, bốn nghìn bước. Ảnh được cắt mặt bằng hộp MTCNN mà nhóm đã tính sẵn và đếm đủ 103.797 ảnh. Sau khi huấn luyện, chương trình tự chấm trên tập test cùng bộ và trên hai bộ khác chưa từng thấy. Phần này mất {e1_min} phút, cũng được tua nhanh.

## S4
Đây là kết quả hai lượt vừa chạy, đặt cạnh lượt cùng seed mà nhóm đã lưu. NUAA: AUC {nuaa_auc}, so với {ref_nuaa_auc} của lượt chạy trên CPU. SynthASpoof: trong cùng bộ, AUC {e1_test_auc}; sang Unidata và Axon chỉ còn {e1_ua_auc}, sang NUAA {e1_nuaa_auc}. Chạy lại trên máy khác không ra giống từng chữ số, nên hai cột chỉ so gần đúng. Lệnh tiếp theo tính lại các bảng trong báo cáo từ kết quả đã lưu, kiểm từng byte xem có trùng bản đã commit, rồi xuất đường ROC và DET.

> Sáu đoạn dưới đọc trên các biểu đồ (thêm 22/12/2026): mỗi biểu đồ một đoạn, hình bám theo lời.

## S4_roc
Đây là đường ROC của lượt vừa chạy. Trục ngang là tỉ lệ ảnh giả lọt qua, trục dọc là tỉ lệ ảnh thật được nhận. Thử trong cùng bộ, đường cong ôm sát góc trên bên trái, gần như hoàn hảo. Sang Unidata và Axon, nó rơi xuống quanh đường chéo: không hơn đoán ngẫu nhiên.

## S4_det
Đường DET vẽ lại đúng dữ liệu đó theo hai loại lỗi, càng gần góc dưới bên trái càng tốt. Điểm hai lỗi bằng nhau ở mức 53 phần trăm, tức là sai hơn một nửa.

## S4_models
Hình này so hai mô hình cùng học trên NUAA rồi thử sang Unidata và Axon, mỗi mô hình 6 seed. AUC trung bình của FSL là 0,475, của ResNet-18 là 0,521: cả hai đều quanh mức ngẫu nhiên.

## S4_seeds
Còn thử ngay trên NUAA, mỗi chấm là một seed. Qua 8 seed, FSL và ResNet-18 ngang nhau: HTER 7,65 so với 7,57 phần trăm.

## S4_synth
Trên SynthASpoof, cả hai mô hình đều dưới mức ngẫu nhiên khi sang miền khác.

## S4_paper
Nhóm không xin được bộ OCIM mà bài báo dùng, nên không đặt các số này cạnh Bảng 4 của bài báo như một phép so sánh trực tiếp.

## S5_enroll
Bây giờ là đăng ký và xác thực. Mỗi người được đăng ký bằng hai ảnh thật. Trước khi lưu, cổng chống giả mạo kiểm tra ảnh có phải ảnh thật không, rồi mới lưu mẫu khuôn mặt 512 chiều. Nhóm đăng ký ba người của bộ NUAA.

## S5_genuine
Cặp thật: một ảnh khác của chính người 0007, chụp ở phiên khác, xưng đúng tên. Xác suất giả gần bằng không, độ tương đồng cosine là {gen_cos}, trên ngưỡng 0,70, nên hệ thống chấp nhận.

## S5_impostor
Cặp impostor: người 0004 xưng là người 0006. Cosine chỉ {imp_cos}, dưới ngưỡng, nên hệ thống từ chối.

## S5_error
Một quyết định sai: đây là ảnh thật của chính người 0004, ở phiên chụp khác, xưng đúng tên. Cosine là {err_cos}, sát dưới ngưỡng 0,70, nên hệ thống từ chối nhầm người thật. Trong 36 lượt thật nhóm thử trước khi quay, 13 lượt bị từ chối như vậy, còn không lượt impostor nào lọt. Nguyên nhân: ngưỡng 0,70 là mặc định lấy từ thư viện, chưa hiệu chỉnh trên dữ liệu này, mà ảnh NUAA nhỏ và đổi góc mặt giữa các phiên. Hạ ngưỡng sẽ bớt từ chối nhầm, nhưng phải đo lại tỉ lệ nhận nhầm trước khi đổi.

## S5_identify
Định danh một-nhiều: không xưng tên, hệ thống so ảnh với cả danh sách đã đăng ký và trả về người giống nhất, kèm cosine của từng ứng viên.

## S6_1
Nhóm kiểm thêm ba hạn chế của phương pháp. Một: trên NUAA, mọi người ở tập train đều có mặt ở tập test, nhưng ở phiên chụp khác, và không ảnh nào trùng. Nghĩa là số trên NUAA đo người đã gặp ở phiên chụp mới, chưa đo được với người lạ.

## S6_2
Hai: mặt nạ DFM chỉ che được 142 trên 256 ô tần số; 114 ô không bao giờ bị che, gồm 113 ô tần số cao ở bốn góc và thành phần một chiều.

## S6_3
Ba: khối SIM chia cho giá trị lớn nhất của cả batch, nên điểm của một ảnh phụ thuộc các ảnh đi cùng. Trên NUAA, điểm lệch tới 0,44 và đổi một đến hai quyết định trên một trăm ảnh. Sửa đúng một dòng để chia theo từng ảnh thì độ lệch biến mất.

> Bốn đoạn dưới đọc trên bảng `s6_ablation.mp4` (thêm 30/12/2026), số lấy từ `seminar2/lanes/minh/{k3,h3,e3}/RESULT.md`.

## S6_k3
Nhóm còn chạy thêm trên SynthASpoof, mỗi cấu hình ba seed. Tắt lần lượt từng thành phần của FSL: chưa thấy khác biệt nào vượt mức nhiễu.

## S6_h3
Tính SIM theo từng ảnh: điểm hết phụ thuộc batch, AUC trong cùng bộ vẫn là 99,99 phần trăm.

## S6_e3
Bản gọn nhẹ: bớt 35 phần trăm số tham số mà không kém trong cùng bộ.

## S6_end
Nhưng khi đổi sang bộ khác, chưa bản nào tốt hơn rõ rệt.

## S7
Mã gốc, lệnh chạy và kết quả của nhóm đều có trong kho. Cảm ơn thầy cô đã theo dõi.
