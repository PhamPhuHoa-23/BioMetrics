# Dữ liệu công khai thay thế (tra ngày 2026-11-11)

Chỉ tính bộ tải được **từ nguồn chính thức, không cần ký**. Bản do cá nhân đăng lại trên Kaggle (ví dụ `immada/casia-fasd`, `minhtranv/msu-mfsd-...`, `mizaku/oulu-npu-test`) **không dùng**: giấy phép gốc cấm phát tán lại, và nhóm không giải thích được nguồn khi bị hỏi.

**Cập nhật 30/12/2026:** nhóm có dùng ba bản rút gọn trên Kaggle (`mizaku/oulu-npu-test`, `minhnh2107/casiafasd`, `minhtranv/msu-mfsd-processed-into-frames`) cho giao thức OCIM. Giảng viên cho phép tải về dùng, miễn không đăng công khai. Dữ liệu chỉ dùng trong đồ án này, không phát tán lại; kết quả ở `seminar2/results/ocim_20261230/`.

## Mở hoàn toàn

| Bộ | Trang chính thức | Điều khoản | Quy mô, loại tấn công | Dùng trong gói này |
|---|---|---|---|---|
| **NUAA Photograph Imposter** | trang tải của NUAA (Tan et al., ECCV 2010) | Chỉ nghiên cứu, phi thương mại; **không chia sẻ lại link** (vì vậy link không nằm trong repo, chỉ trong file cục bộ `seminar2/data/.nuaa_drive_id`, đã gitignore) | 15 người; 5.105 ảnh thật, 7.509 ảnh giả; chỉ tấn công ảnh in; có danh sách train/test chính thức | **Đang chạy:** `kaggle/nuaa_main.py`, FSL so với ResNet-18, 3 seed |
| **CelebA-Spoof** | https://github.com/ZhangYuanhan-AI/CelebA-Spoof | Chỉ nghiên cứu, phi thương mại; không phát tán lại (được sao chép nội bộ một nơi) | 625.537 ảnh, 10.177 người; in, phát lại, mặt nạ; khoảng 77 GB chia 50 phần | Chưa dùng: quá lớn cho một kernel Kaggle, và tải lại lên Kaggle thành dataset dùng chung là vi phạm điều khoản |

Ghi chú NUAA: một lần tra khác cho rằng NUAA cần ký thỏa thuận gửi email cho tác giả; đã đọc lại trang chính thức ngày
2026-11-11: link tải hiển thị công khai, trang không nhắc tới thỏa thuận, chữ ký hay email. Điều khoản chỉ là: dùng cho
nghiên cứu, phi thương mại, không phát tán lại dữ liệu hay link, trích dẫn bài ECCV 2010.

## Mẫu do chính công ty dữ liệu đăng trên Kaggle (dùng được, giấy phép rõ)

| Bộ trên Kaggle | Chủ sở hữu | Giấy phép | Nội dung mẫu |
|---|---|---|---|
| `tapakah68/anti-spoofing` | Unidata | CC BY-NC-ND 4.0 | 9 người: selfie thật, video thật, video ảnh in A4, video ảnh cắt rời, video phát lại |
| `trainingdatapro/anti-spoofing-live` | Unidata (TrainingData.pro) | CC BY-NC-ND 4.0 | khoảng 30 người: selfie thật + video thật, nhiều điện thoại |
| `tapakah68/monitors-replay-attacks-dataset` | Unidata | CC BY-NC-ND 4.0 | 10 video phát lại trên màn hình máy tính |
| `axondata/liveness-detection-real-and-display-attacks-5k` | Axon Labs | CC BY-NC 4.0 | 5 ảnh thật, 5 video phát lại trên màn hình |
| `axondata/3d-mannequin-dataset-for-liveness-detection` | Axon Labs | CC BY-NC 4.0 | 20 ảnh mặt ma-nơ-canh 3D |

Đây là bản mẫu của bộ dữ liệu thương mại, do chủ sở hữu tự đăng kèm giấy phép phi thương mại (khác bản cá nhân đăng lại).
Quá nhỏ để huấn luyện, nhưng đủ làm **tập kiểm tra khác bộ dữ liệu, tách theo loại tấn công** (ISO/IEC 30107-3):
`kaggle/crossdata_main.py`. Không phát tán lại dữ liệu (ND/NC); chỉ báo số liệu.

## Có form, không phải ký (sinh viên tự xin được)

**SynthASpoof** (Fraunhofer IGD, CVPRW 2023, https://github.com/meilfang/SynthASpoof): ảnh tổng hợp, CC BY-NC-SA 4.0,
form với email trường. Dùng để huấn luyện. Hướng dẫn: `emails/07_SynthASpoof.md`.
Zalo AI 2022 liveness: có link tải trực tiếp nhưng không ghi giấy phép, nên không dùng.

## Vân tay, mống mắt, tĩnh mạch (gần chương 20 hơn)

Không bộ nào mở hoàn toàn. Dễ nhất là **LivDet Fingerprint** (2009 đến 2015): chỉ cần gửi email với tên, đơn vị,
địa chỉ (https://livdet.org/registration.php), lúc tra không thấy yêu cầu ký. Thư soạn sẵn: `emails/06_LivDet-Fingerprint.md`.
LivDet 2015 có vật liệu giả chưa gặp ở tập test, kiểm đúng lo ngại "ROC gộp che một vật liệu" của chương 20.
Các bộ khác đều cần thỏa thuận do giảng viên ký: Notre Dame (NDCLD15, NDIris3D), IIITD Contact Lens, MSU-FPAD,
Idiap VERA (tĩnh mạch ngón tay, bàn tay), SCUT-SFVD; CASIA-Iris-Syn cần đăng ký tài khoản và được duyệt.
Không tìm thấy bộ dữ liệu giả mạo đa phổ nào công khai (gần nhất với cảm biến MSI của chương).

## Bài báo khác có dữ liệu mở

Không tìm được bài nào từ 2022, ở hội nghị hoặc tạp chí được đề cho phép, vừa có mã công khai vừa chỉ dùng dữ liệu
mở hoàn toàn. Gần nhất: CFD-PAD (Liu et al., IEEE TIFS 2022, mã https://github.com/kongzhecn/cfd-pad), vân tay, vật
liệu chưa gặp, nhưng dùng LivDet 2017 (phải xin). Kết luận: giữ bài Cao & Ma (đã được duyệt, Seminar 2 phải chạy lại
đúng bài này); đổi bài phải hỏi TA trước vì đề yêu cầu bài được duyệt và không trùng nhóm khác.

## Cần form hoặc thỏa thuận (cùng cách xin như OCIM)

Rose-Youtu (form và thỏa thuận), SiW / SiW-Mv2 (thỏa thuận MSU), CASIA-SURF / CeFA, WMCA, Replay-Mobile, 3DMAD (Idiap, EULA). LCC-FASD, Zalo AI 2022, MSU-USSA, WFAS: không tìm được nguồn chính thức công khai.

## Không dùng nếu chưa hỏi giảng viên

**UniAttack** (link OneDrive có mật khẩu trong README của mã gốc UniDefense): tác giả bài báo phát hành, nhưng được làm từ OULU-NPU, HQ-WMCA, SiW-Mv2, tức các bộ cần ký thỏa thuận. Dùng có thể vi phạm EULA của các bộ gốc; chỉ dùng khi giảng viên đồng ý.

## Hệ quả cho Seminar 2

- NUAA cho **kết quả đầu tiên trên mặt người thật** và một checkpoint cho demo, hoàn toàn bằng dữ liệu mở. Đây **không phải** tái lập Bảng 1: NUAA chỉ có ảnh in và tập train, test cùng một bộ, nên kiểm được "phương pháp chạy và học được", không kiểm được khả năng tổng quát hóa sang miền mới.
- Tái lập Bảng 1 vẫn cần 4 bộ OCIM (thư trong `emails/`).
- Nếu muốn một phép thử khác miền chỉ bằng dữ liệu mở: huấn luyện trên một phần CelebA-Spoof, thử trên NUAA. Việc này cần tải CelebA-Spoof theo từng phần ngay trong kernel, khá tốn công; chưa làm.
