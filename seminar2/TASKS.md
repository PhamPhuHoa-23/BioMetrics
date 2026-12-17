# Phân công Seminar 2 và phần core của Đồ án cuối kỳ (cập nhật 17/12/2026)

Mốc: lớp 22/12 12:40 · nộp Seminar 2 31/12 23:59 · nộp Đồ án 15/01/2027 23:59.

## Nguyên tắc chung
- Kết quả chính chạy trên **mã gốc** `docs/UniDefense` (dùng như một thư viện, đã có 4 bản vá trong `seminar2/patches/apply_compat.py`). `seminar2/models/fsl_core.py` chỉ dùng để đọc hiểu, không đưa vào kế hoạch thí nghiệm chính.
- Mọi lượt chạy dài làm trên Kaggle, không chạy trên máy cá nhân. Chỉ bắt đầu lượt chạy dài sau khi Hòa xác nhận.
- Mỗi người commit bằng **tài khoản GitHub của mình**, không viết lại lịch sử. Dùng công cụ AI thì khai báo ở phụ lục. Mỗi người phải giải thích được phần của mình khi vấn đáp.
- Mỗi việc ghi rõ: sản phẩm nằm ở đâu, và "xong khi" nào.

## Hòa (trưởng nhóm)
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| H1 | Kiểm chứng "đường tắt tần số" của bài báo bằng checkpoint của nhóm (tái lập Algorithm 1; repo gốc không có mã này). Chốt cách gom dải, số ảnh, ngưỡng AUC | `seminar2/analysis/freq_shortcut_audit.py`, `seminar2/results/freq_audit_*/` (JSON + hình kiểu Hình 3) | Có hình so R và A của FSL với ResNet-18, kèm một trang kết luận ủng hộ hay phản bác bài báo |
| H2 | Chọn hướng cải tiến cho đồ án (không làm kiểu vá từng bước), dựa trên kết quả H1 | Ghi chú 1–2 trang | Có giả thuyết, cách đo và tiêu chí dừng ghi trước |
| H3 | Đọc source gốc theo lộ trình: `model/modules.py` → `model/fsl.py` → `loss/triplet_loss.py` → `engine/abstract_engine.py` → `engine/ocim_engine.py` | Ghi chú nội bộ | Trả lời được DFM và SIM chạy trên tensor nào, tổng mất mát gồm những gì |

## Minh — core 1: tái lập
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| M1 | Đối chiếu từng dòng Bảng đối chiếu mã–công thức (`seminar2/report/main.tex` §2.1) với `docs/UniDefense` commit `6213c4e`: tên file, hàm, số dòng | Commit sửa `main.tex` | Mỗi dòng bảng đã kiểm |
| M2 | Chạy E1 trên mã gốc: `train_synthaspoof.py --model fsl_official` và `--model erm`, 3 seed (2022, 2023, 2024) | `seminar2/results/synthaspoof_e1_*/` | Có kết quả 6 lượt và bảng trung bình ± độ lệch chuẩn từ `eval/aggregate_runs.py` |

## Nguyên — core 2: dữ liệu và đánh giá
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| N1 | Xác nhận file hộp mặt MTCNN đủ 103.797 khóa, loader chạy với `--require-boxes` | Log kiểm trong `seminar2/results/` | Log không lỗi |
| N2 | Chạy thử 200 bước `fsl_official` và `erm` trên Kaggle (smoke) trước khi Minh chạy E1 | Log smoke | Cả hai chạy xong không lỗi |
| N3 | Đánh giá chéo các checkpoint E1 trên NUAA và Unidata/Axon, ngưỡng chọn trên `dev`; xuất ROC/DET bằng `eval/metrics.py --plot-dir` | `seminar2/results/synthaspoof_e1_*/crossdata/` | Có bảng 5 chỉ số và 3 biểu đồ |
| N4 | Cập nhật `seminar2/README.md` đúng lệnh đã chạy ở N2, N3 | Commit README | Người ngoài chép lệnh là chạy được |

## Kiệt — core 3: cắt bỏ thành phần
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| K1 | Chạy 4 file test (`test_metrics`, `test_synthaspoof`, `test_fsl_core`, `test_train_synthaspoof`) trên Kaggle CPU | `seminar2/results/tests_*/pytest.log` | Log có trong repo, ghi rõ test nào pass hoặc fail |
| K2 | Cắt bỏ trên mã gốc theo Bảng 4 của bài báo: (a) bỏ mất mát tần số (`--lambda-lf 0`), (b) bỏ mất mát bộ ba (`--lambda-triplet 0`); (c) tắt DFM và (d) tắt SIM cần một bản vá nhỏ trong `seminar2/patches/` | Script và `seminar2/results/ablation_*/` | 4 cấu hình × 3 seed, bảng so với FSL đầy đủ có khoảng tin cậy ghép cặp |
| K3 | Kiểm mọi con số trong `main.tex` với file nguồn | `seminar2/notes/number_audit.md` | Mỗi số có file và dòng nguồn, chỗ lệch được sửa |

## Quý — core 4: kiểm chứng hạn chế và video
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| Q1 | Kiểm người ở danh sách train và test của NUAA có trùng không (xem tên file có chứa mã người không) | `seminar2/data/check_nuaa_overlap.py`, `seminar2/results/nuaa_overlap.json` | Có kết luận trùng hay không |
| Q2 | Kiểm từng mục `seminar2/report/refs.tex` theo chuẩn IEEE, tra DOI | Commit sửa | Mỗi mục có DOI hoặc URL |
| Q3 | Kiểm hạn chế SIM của mã gốc: nạp checkpoint FSL từ Release, chấm cùng 100 ảnh với batch 1 và batch 96, báo chênh lệch điểm và AUC (suy luận CPU, không huấn luyện) | `seminar2/analysis/sim_batch_dependence.py`, kết quả JSON | Có bảng chênh lệch |
| Q4 | Thống kê vùng phủ của mặt nạ DFM trong mã gốc (142/256 ô, 113 ô góc không bị che) | `seminar2/analysis/dfm_coverage.py` | Có số và hình mặt nạ |
| Q5 | Kịch bản video 5–10 phút theo 6 mục của đề, mỗi bước có lệnh gõ, thời lượng và mẫu dùng; sau đó quay và dựng video, đưa lên Drive, chia sẻ cho giảng viên và TA | `seminar2/video/script.md`, `url.txt` | Kịch bản chạy lại được từng bước |

## Thứ tự phụ thuộc
N1 → N2 → (Minh chạy M2) → N3. K2 chạy song song sau N2. Q3, Q4 độc lập, làm được ngay.
