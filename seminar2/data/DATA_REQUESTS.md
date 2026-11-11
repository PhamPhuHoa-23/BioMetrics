# Xin dữ liệu cho Seminar 2

Cả năm bộ dữ liệu đều có giấy phép. Người ký phải là **giảng viên có biên chế chính thức**, gửi từ **email trường** (các trang từ chối gmail, yahoo). Sinh viên không tự ký được. Thông tin tra ngày 2026-11-11 từ trang chính thức; trang nào không mở được thì ghi rõ, nhóm cần mở lại bằng trình duyệt để đọc điều khoản trước khi gửi.

| Bộ | Dùng cho | Trang chính thức | Cách xin | Ghi chú |
|---|---|---|---|---|
| OULU-NPU (O) | OCIM | https://sites.google.com/site/oulunpudatabase/download | Tải EULA, giảng viên ký, gửi theo địa chỉ ghi trong EULA | Đã mở được trang |
| CASIA-FASD (C) | OCIM | http://www.cbsr.ia.ac.cn/english/FaceAntiSpoofDatabases.asp | In, ký "Agreement for using CASIA database", tải lên trang nộp; được duyệt thì nhận tài khoản qua email, 48 giờ để tải | Trang không mở được khi tra; thông tin từ đoạn trích tìm kiếm |
| Replay-Attack (I) | OCIM | https://www.idiap.ch/en/dataset/replay-attack | Theo trang Idiap | Trang không mở được khi tra |
| MSU-MFSD (M) | OCIM | http://biometrics.cse.msu.edu/Publications/Databases/MSUMobileFaceSpoofing/index.htm | Điền, ký Agreement.pdf trên trang, gửi email cho người liên hệ ghi trên trang; link tải sống 72 giờ | Trang không mở được khi tra |
| HQ-WMCA | Đề xuất TC5 | https://zenodo.org/records/4288225 | Form yêu cầu truy cập trên Zenodo: tên, tổ chức, chức danh, email học thuật, URL xác minh | Đã mở được trang; bản tiền xử lý miễn phí |

Ưu tiên: xin cả bốn bộ OCIM trước (tái lập Bảng 1). HQ-WMCA chỉ cần nếu nhóm thử đề xuất ở TC5.

## Mẫu thư (giảng viên gửi, tiếng Anh)

> Subject: Request for access to the <DATASET> database for academic research
>
> Dear <DATASET> maintainers,
>
> I am <full name>, <title> at the Faculty of Information Technology, University of Science, Vietnam National University Ho Chi Minh City. I would like to request access to the <DATASET> database for non-commercial academic use in our Biometrics course, where a student group is reproducing a published face anti-spoofing method (J. Cao and C. Ma, "Towards generalized face anti-spoofing from a frequency shortcut view," WACV 2025) under the standard OCIM cross-domain protocol.
>
> Please find attached the signed license agreement. The data will be stored on university-controlled storage, used only by the named students under my supervision, not redistributed, and deleted at the end of the course. Any publication will cite the database as required.
>
> Institutional page: <URL of the lecturer's staff page>
>
> Best regards,
> <full name>, <title>
> <institutional email>

## Sau khi có dữ liệu

    python seminar2/data/prepare_ocim.py --dataset O --src <raw>/Oulu_NPU --root <ocim_root>
    # lặp lại với C, I, M

Rồi nén `<ocim_root>` thành một Kaggle dataset **riêng tư** (không công khai, vì giấy phép cấm phát tán lại) và chạy `seminar2/kaggle/build_kernel.py` ở chế độ dữ liệu thật (xem README).
