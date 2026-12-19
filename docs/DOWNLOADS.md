# Danh sách link tải (Seminar 2, mục 4 của đề: cách tải và chuẩn bị dữ liệu)

Tra ngày 2026-12-19. Trạng thái là mã HTTP khi mở link từ máy nhóm; "cần đăng ký" nghĩa là trang mở được nhưng dữ liệu phải xin quyền. Kho GitHub không chứa ảnh sinh trắc, khóa API hay trọng số lớn; mọi thứ nặng nằm ở các link dưới đây.

## 1. Bài báo và mã gốc

| Mục | Link | Ghi chú |
|---|---|---|
| Bài gốc: Cao và Ma, "Towards Generalized Face Anti-Spoofing from a Frequency Shortcut View", WACV 2025 | https://openaccess.thecvf.com/content/WACV2025/papers/Cao_Towards_Generalized_Face_Anti-Spoofing_from_a_Frequency_Shortcut_View_WACV_2025_paper.pdf | 200 |
| Mã gốc UniDefense (submodule `docs/UniDefense`, commit `6213c4e`) | https://github.com/VISION-SJTU/UniDefense | 200 |
| Kho của nhóm | https://github.com/PhamPhuHoa-23/BioMetrics | kho riêng, mời tài khoản TA |
| SynthASpoof, bài và mã của Fang et al. (CVPRW 2023) | https://github.com/meilfang/SynthASpoof | 200 |

## 2. Trọng số

| Mục | Link | Ghi chú |
|---|---|---|
| 31 checkpoint NUAA (kèm `SHA256SUMS.txt`, 32 tệp, khoảng 1,45 GB) | https://github.com/PhamPhuHoa-23/BioMetrics/releases/tag/checkpoints-nuaa-20261113 | Release tiền phát hành. `seminar2/demo/run_demo.py` tự tải `v1_fsl_best_s2022.bin` và kiểm SHA-256 |
| ResNet-18 ImageNet (bộ mã hóa của FSL, qua `timm`) | https://huggingface.co/timm/resnet18.a1_in1k | 200 |
| FaceNet VGGFace2 cho bước xác thực 1:N của LiveCheck | https://github.com/timesler/facenet-pytorch | 200; trọng số tự tải lần đầu (khoảng 107 MB) |

## 3. Dữ liệu dùng trực tiếp

| Bộ | Link | Giấy phép và cách lấy |
|---|---|---|
| SynthASpoof (103.797 ảnh, dùng để huấn luyện) | Nguồn: https://github.com/meilfang/SynthASpoof (form xin bằng email trường). Bản sạch của nhóm: https://www.kaggle.com/code/chinguyeen/bio-data-synthaspoof-fetch/output (`SynthASpoof.zip` 12,37 GB, SHA-256 `08a1422c6ba0c7c9814b6f4d9531fe5e38dc05353848989e56ccb50a9498ff48`) | CC BY-NC-SA 4.0. Bản Kaggle riêng tư, chỉ tài khoản được Nguyên chia sẻ mới đọc được |
| Unidata, mẫu `anti-spoofing` | https://www.kaggle.com/datasets/tapakah68/anti-spoofing | 200, CC BY-NC-ND 4.0 |
| Unidata, `anti-spoofing-live` | https://www.kaggle.com/datasets/trainingdatapro/anti-spoofing-live | 200, CC BY-NC-ND 4.0 |
| Unidata, `monitors-replay-attacks-dataset` | https://www.kaggle.com/datasets/tapakah68/monitors-replay-attacks-dataset | 200, CC BY-NC-ND 4.0 |
| Axon Labs, `liveness-detection-real-and-display-attacks-5k` | https://www.kaggle.com/datasets/axondata/liveness-detection-real-and-display-attacks-5k | 200, CC BY-NC 4.0 |
| Axon Labs, `3d-mannequin-dataset-for-liveness-detection` | https://www.kaggle.com/datasets/axondata/3d-mannequin-dataset-for-liveness-detection | 200, CC BY-NC 4.0 |
| NUAA Photograph Imposter (Tan et al., ECCV 2010) | Link tải do chủ bộ dữ liệu cung cấp; điều khoản cấm phát tán lại link, nên **không** ghi vào kho. Mỗi người tự lấy từ trang công bố của bài ECCV 2010 và ghi vào tệp gitignore `seminar2/data/.nuaa_drive_id` | Chỉ nghiên cứu, phi thương mại |

## 4. Dữ liệu OCIM và dữ liệu mở rộng (cần đăng ký hoặc chữ ký giảng viên)

| Bộ | Link | Điều kiện |
|---|---|---|
| OULU-NPU | https://sites.google.com/site/oulunpudatabase/download | 200; ký thỏa thuận, giảng viên ký, đơn mẫu ở `seminar2/data/emails/` |
| CASIA-FASD | http://www.cbsr.ia.ac.cn/english/FaceAntiSpoofDatabases.asp | Ký "Agreement for using CASIA database", tải lên trang nộp |
| Replay-Attack | https://www.idiap.ch/en/dataset/replay-attack | 200; theo trang Idiap |
| MSU-MFSD | http://biometrics.cse.msu.edu/Publications/Databases/MSUMobileFaceSpoofing/index.htm | Ký Agreement.pdf, gửi email; link tải sống 72 giờ |
| HQ-WMCA | https://zenodo.org/records/4288225 | Form yêu cầu truy cập (trang trả 403 cho trình tự động, mở bằng trình duyệt) |
| LivDet Fingerprint | https://livdet.org/registration.php | Đăng ký bằng email (trang trả 406 cho trình tự động, mở bằng trình duyệt) |
| CelebA-Spoof | https://github.com/ZhangYuanhan-AI/CelebA-Spoof | Chưa dùng: khoảng 77 GB, phi thương mại |
| CFD-PAD (bài tham khảo cho vân tay) | https://github.com/kongzhecn/cfd-pad | Chưa dùng |

Chi tiết điều khoản từng bộ: `seminar2/data/DATA_REQUESTS.md` và `seminar2/data/PUBLIC_ALTERNATIVES.md`. README mục 4 trỏ về tệp này.
