# Phân công Seminar 2 và phần core của Đồ án cuối kỳ (cập nhật 17/12/2026, bản 2: tách lane)

Mốc: lớp 22/12 12:40 · nộp Seminar 2 31/12 23:59 · nộp Đồ án 15/01/2027 23:59.

## Nguyên tắc tách việc
1. **Mỗi người một lane riêng, làm tuần tự từ bước 1 đến hết.** Không bước nào của người này chờ kết quả của người khác. Cần dữ liệu thì tự tạo trong lane của mình.
2. **Mỗi người chỉ ghi vào thư mục của mình: `seminar2/lanes/<tên>/`** (script, log, kết quả, `RUN.md` ghi lệnh đã chạy, `RESULT.md` ghi kết luận một trang). Không sửa file của lane khác.
3. **File dùng chung (`seminar2/report/main.tex`, `README.md`, `patches/`) chỉ Hòa sửa** ở bước gộp cuối. Các bạn nộp `RESULT.md`, Hòa đưa vào báo cáo.
4. Kết quả chính chạy trên **mã gốc** `docs/UniDefense` (dùng như thư viện, 4 bản vá sẵn trong `seminar2/patches/apply_compat.py`). `fsl_core.py` chỉ để đọc.
5. Chạy dài làm trên Kaggle, không chạy máy cá nhân. Mỗi lane có một bước smoke ngắn trước; **gửi Hòa thời gian đo được và số lượt chạy, Hòa gật đầu rồi mới chạy full** (hạn mức Kaggle dùng chung).
6. Mỗi người commit bằng **tài khoản GitHub của mình**, không viết lại lịch sử, dùng AI thì khai ở phụ lục, và giải thích được lane của mình khi vấn đáp.

Mỗi bước ghi: sản phẩm, "xong khi".

---

## Lane Hòa: `seminar2/lanes/hoa/` — kiểm chứng giả thuyết và hướng cải tiến
Chỉ dùng checkpoint có sẵn (Release `checkpoints-nuaa-20261113`) và mã gốc.
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| H1 | Đọc source gốc: `model/modules.py` → `model/fsl.py` → `loss/triplet_loss.py` → `engine/abstract_engine.py` → `engine/ocim_engine.py` | `notes_source.md` | Trả lời được DFM, SIM chạy trên tensor nào, tổng mất mát gồm gì |
| H2 | Tái lập Algorithm 1 (đường tắt tần số) trên checkpoint của nhóm: 256 dải, 500 ảnh, τ=90% | `freq_shortcut_audit.py`, `freq_audit/` (JSON + hình kiểu Hình 3) | Có R và A của FSL và ResNet-18 |
| H3 | Chọn một hướng cải tiến đánh vào nguyên nhân gốc, dựa trên H2 | `improvement_note.md` (1–2 trang) | Có giả thuyết, cách đo, tiêu chí dừng ghi trước |
| H4 | **Bước gộp cuối** (sau khi các lane nộp `RESULT.md`): đưa vào `main.tex`, build PDF, đếm 4–6 trang | `Nhom01_..._Seminar2.pdf` | PDF đạt yêu cầu |

## Lane Minh: `seminar2/lanes/minh/` — tái lập kết quả trên SynthASpoof
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| M1 | Đối chiếu từng dòng Bảng đối chiếu mã–công thức (`main.tex` §2.1) với `docs/UniDefense` commit `6213c4e`: file, hàm, số dòng | `code_mapping_check.md` (dòng nào đúng, dòng nào sửa thành gì) | Mỗi dòng bảng đã kiểm |
| M2 | Smoke 200 bước `--model fsl_official` và `--model erm` trên Kaggle, đo thời gian một lượt | `smoke/` + thời gian gửi Hòa | Cả hai chạy không lỗi |
| M3 | Sau khi Hòa gật đầu: E1 đủ 3 seed (2022–2024) cho `fsl_official` và `erm` | `e1/` | 6 lượt xong |
| M4 | Tổng hợp bằng `eval/aggregate_runs.py` | `RESULT.md` + bảng trung bình ± độ lệch chuẩn | Bảng đủ 6 lượt |

## Lane Nguyên: `seminar2/lanes/nguyen/` — dữ liệu và đánh giá chéo miền
Chỉ dùng checkpoint có sẵn, không chờ kết quả của Minh.
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| N1 | Kiểm file hộp mặt MTCNN đủ 103.797 khóa; chạy loader với `--require-boxes` | `box_check.log` | Log không lỗi |
| N2 | Chạy lại đánh giá chéo miền cho 30 checkpoint NUAA trên NUAA test và Unidata/Axon (ngưỡng chọn trên `dev`) bằng `eval/metrics.py`, đối chiếu với `results/crossdata_allseeds_20261113/RESULTS.md` | `reproduce_crossdata/` | Số khớp bản cũ, hoặc ghi rõ chỗ lệch |
| N3 | Vẽ ROC, DET và phân bố điểm cho FSL và ResNet-18 (`--plot-dir`), tách theo loại tấn công (in A4, cut-out, replay, mannequin) | `figures/` | Có 3 loại biểu đồ |
| N4 | Viết `RUN.md`: đúng các lệnh đã chạy ở N1–N3 | `RUN.md`, `RESULT.md` | Người ngoài chép lệnh là chạy được |

## Lane Kiệt: `seminar2/lanes/kiet/` — cắt bỏ thành phần trên mã gốc
Tự có bản đối chứng FSL đầy đủ của mình (không lấy từ Minh), nên lane khép kín.
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| K1 | Chạy 4 file test (`test_metrics`, `test_synthaspoof`, `test_fsl_core`, `test_train_synthaspoof`) trên Kaggle CPU | `tests/pytest.log` | Log ghi rõ test nào pass hoặc fail |
| K2 | Viết bản vá tắt DFM và tắt SIM trên mã gốc; smoke 200 bước cho cả 6 cấu hình, đo thời gian | `patches/`, `smoke/` + thời gian gửi Hòa | Cả 6 cấu hình chạy không lỗi |
| K3 | Sau khi Hòa gật đầu: 6 cấu hình × 3 seed: đầy đủ (đối chứng), bỏ mất mát tần số (`--lambda-lf 0`), bỏ bộ ba (`--lambda-triplet 0`), tắt DFM, tắt SIM, và một cấu hình Hòa chọn ở H3 nếu cần | `ablation/` | Mọi lượt xong |
| K4 | Bảng cắt bỏ so với đối chứng có khoảng tin cậy ghép cặp; kiểm mọi con số hiện có trong `main.tex` với file nguồn đã có sẵn trong repo | `RESULT.md`, `number_audit.md` | Mỗi số có file và dòng nguồn |

## Lane Quý: `seminar2/lanes/quy/` — kiểm chứng hạn chế bằng suy luận (CPU) và tài liệu
Không huấn luyện, chỉ dùng checkpoint có sẵn và mã gốc.
| # | Việc | Sản phẩm | Xong khi |
|---|---|---|---|
| Q1 | Kiểm người ở danh sách train và test của NUAA có trùng không (tên file có mã người không) | `check_nuaa_overlap.py`, `nuaa_overlap.json` | Có kết luận trùng hay không |
| Q2 | Thống kê vùng phủ của mặt nạ DFM trong mã gốc (142/256 ô, 113 ô góc không bị che) | `dfm_coverage.py`, hình mặt nạ | Có số và hình |
| Q3 | Kiểm hạn chế SIM: nạp một checkpoint FSL, chấm cùng 100 ảnh với batch 1 và batch 96, báo chênh lệch điểm và AUC | `sim_batch_dependence.py`, JSON | Có bảng chênh lệch |
| Q4 | Kiểm từng mục `seminar2/report/refs.tex` theo chuẩn IEEE, tra DOI | `refs_check.md` (mục nào sửa thành gì) | Mỗi mục có DOI hoặc URL |
| Q5 | Kịch bản video 5–10 phút theo 6 mục của đề, mỗi bước có lệnh gõ, thời lượng và mẫu dùng. Quay video khi các lane khác đã nộp | `script.md`, `RESULT.md` | Kịch bản chạy lại được từng bước |

---

## Thứ tự thực hiện
- Giai đoạn 1 (song song, độc lập): năm lane làm tuần tự bên trong từng lane. Điểm duy nhất cần Hòa: gật đầu chạy full ở M3 và K3.
- Giai đoạn 2 (gộp): Hòa làm H4. Quý quay video sau khi có kết quả.
