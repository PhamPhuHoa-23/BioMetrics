# Sinh trắc học (CSC14112): Tái lập và Đánh giá Phương pháp Chống Giả mạo Khuôn mặt (Nhóm 01, HCMUS)

## 1. Mô tả ngắn và trích dẫn bài báo gốc

Kho mã này phục vụ Seminar 1, Seminar 2 và Đồ án cuối kỳ môn **Sinh trắc học** (Khoa Công nghệ Thông tin, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM) của **Nhóm 01**:
Phạm Phú Hòa (23122030), Huỳnh Trung Kiệt (23122039), Đào Sỹ Duy Minh (23122041), Trần Chí Nguyên (23122044), Nguyễn Lâm Phú Quý (23122048).

- **Chương sách phân công:** K. A. Nixon, V. Aimale, and R. K. Rowe, "Spoof detection schemes," in *Handbook of Biometrics*, A. K. Jain, P. Flynn, and A. A. Ross, Eds. New York, NY, USA: Springer, 2008, ch. 20, pp. 403-423, doi: `10.1007/978-0-387-71041-9_20`.
- **Bài báo tái lập (chuẩn IEEE):** J. Cao and C. Ma, "Towards generalized face anti-spoofing from a frequency shortcut view," in *Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV)*, 2025, pp. 1005-1015, doi: `10.1109/WACV61041.2025.00107`.
- **Mã nguồn gốc của tác giả:** `VISION-SJTU/UniDefense` (https://github.com/VISION-SJTU/UniDefense), cố định tại commit `6213c4e` qua git submodule `docs/UniDefense`.

Phương pháp **FSL (Frequency Shortcut Learning)** giải bài toán tổng quát hóa miền cho chống giả mạo khuôn mặt (*Face Anti-Spoofing*, FAS) bằng ba cơ chế: (a) bộ tự mã hóa tái tạo ảnh xám tối ưu trên phổ tần số theo mảnh ảnh, (b) che dải tần động (*Dynamic Frequency Masking*, DFM) chọn mặt nạ làm tăng mất mát phân loại mạnh nhất, và (c) điều biến ức chế phong cách (*Style Inhibited Modulation*, SIM) đo sai khác giữa nhánh mã hóa (ảnh màu) và nhánh giải mã (ảnh xám) trên miền tần số. Nhóm tái lập mã gốc (kèm bản vá tương thích), đánh giá bằng bộ 5 chỉ số sinh trắc chuẩn (gồm đường ROC/DET và worst-case APCER theo ISO/IEC 30107-3), xây dựng web demo LiveCheck và triển khai hướng cải tiến gọn nhẹ theo miền tần số.

## 2. Cấu trúc thư mục

Kho mã tách bạch giữa **phần mã nhóm tự viết** và **phần kế thừa từ mã gốc** (sẵn sàng dùng trực tiếp làm thư mục `Source/` cho Đồ án cuối kỳ):

### Phần mã kế thừa từ tác giả (git submodule)
- `docs/UniDefense/` (`VISION-SJTU/UniDefense`, commit `6213c4e`): mã nguồn chính thức của bài báo (mô hình `model/fsl.py`, `model/modules.py`, engine `engine/ocim_engine.py`, `engine/abstract_engine.py`, mất mát `loss/triplet_loss.py`, bộ đọc `dataset/ocim.py`, cấu hình `config_template/ocim/model_fsl.yml`). Nhóm không sửa trực tiếp lịch sử submodule mà áp bản vá tương thích rõ ràng qua `seminar2/patches/apply_compat.py`.

### Phần mã và tài liệu nhóm tự viết
| Đường dẫn | Vai trò |
|---|---|
| `requirements.txt` | Danh sách thư viện cài đặt gốc cho huấn luyện, đánh giá, vẽ ROC/DET và web demo |
| `STATE.md` | Nhật ký tiến độ, các mốc nộp bài và quyết định kỹ thuật của nhóm |
| `seminar1/` | Báo cáo Seminar 1 (`submission/`, mã nguồn LaTeX `report/`, ghi chú `notes/`) |
| `seminar2/report/` | Báo cáo Seminar 2 bằng LaTeX (cùng template Kaobook B4 với Seminar 1, chuẩn 4-6 trang nội dung) |
| `seminar2/patches/` | Bản vá tương thích 4 chỗ (`apply_compat.py`) để mã gốc chạy được trên PyTorch mới và Kaggle chỉ đọc |
| `seminar2/data/` | Script chuẩn bị và nạp dữ liệu không rò rỉ danh tính (`prepare_ocim.py`, `prepare_nuaa.py`, `make_synthetic_ocim.py`, `synthaspoof.py`, `precompute_synthaspoof_boxes.py`, mẫu thư xin dữ liệu `emails/`) |
| `seminar2/baseline/` | Baseline công bằng `erm_resnet18.py` (cùng dữ liệu, bộ tối ưu và quy trình chấm với FSL) |
| `seminar2/models/` | Phần cốt lõi FSL nhóm tự cài đặt độc lập (`fsl_core.py`, đối chiếu khớp logit với `docs/UniDefense`), nhánh ablation (`fsl_ablation_base`) và bản cải tiến gọn nhẹ (`fsl_improved`: 7,87M tham số, 4,81 GFLOPs) |
| `seminar2/train_synthaspoof.py` | Pipeline huấn luyện và đánh giá 70/15/15 không trùng danh tính trên `SynthASpoof` kèm kiểm thử chéo `Unidata/Axon` và `NUAA` |
| `seminar2/eval/` | Bộ 5 chỉ số sinh trắc thống nhất (`metrics.py`), vẽ đường cong ROC/DET và phân rã từng loại tấn công (`plots.py`), tổng hợp nhiều seed với bootstrap 2 tầng (`aggregate_runs.py`), kiểm thử tự động (`test_metrics.py`) |
| `seminar2/kaggle/` | Script đóng gói và chạy thực nghiệm trên Kaggle (`build_kernel.py`, `smoke_main.py`, `nuaa_main.py`, `full_main.py`, `crossdata_main.py`) |
| `seminar2/local/` | Mã thử nghiệm cục bộ các biến thể khối toán tử Fourier trên SiW-Mv2 (`make_variants.py`, `run_siw_types.py`, `eval_frames.py`) |
| `seminar2/demo/` | Web demo **LiveCheck** (FastAPI + HTML/CSS/JS trong `demo/web/`), trình khởi chạy một lệnh (`demo/run_demo.py`) và demo dòng lệnh (`demo/infer.py`) |
| `seminar2/results/` | Kết quả JSON và tổng hợp đã chạy (smoke, NUAA 8 seed, ablation 8 seed, cross-dataset 6 seed, pilot SiW-Mv2) |
| `seminar2/slides/` | Slide thuyết trình nội bộ và kịch bản trình bày (`make_numbers.py` sinh số tự động từ JSON) |
| `analysis/` | Script đo độc lập chi phí mô hình (`fsl_cost.py`: tham số, GFLOPs, độ trễ suy luận) |

## 3. Hướng dẫn cài đặt

- **Phiên bản Python:** khuyến nghị `3.10` đến `3.13` (môi trường smoke Kaggle T4 đo được Python `3.13.16`, PyTorch `2.11.0+cu130`, CUDA `13.0`; 3 gói lõi khóa phiên bản cứng trong `requirements.txt` là `timm==0.9.16`, `albumentations==1.4.2`, `lmdb==1.4.1`).
- **Tải mã nguồn kèm submodule và cài thư viện:**

```bash
git clone --recurse-submodules https://github.com/PhamPhuHoa-23/BioMetrics.git
cd BioMetrics
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps facenet-pytorch
python seminar2/patches/apply_compat.py docs/UniDefense
```

Lưu ý:
- `facenet-pytorch` được cài riêng với `--no-deps` để tránh ép hạ phiên bản `torch`/`Pillow`. Nếu bỏ qua, web demo `LiveCheck` vẫn chạy bằng bộ dò mặt dự phòng OpenCV Haar nhưng có thể bỏ sót mặt cắt sát.
- `apply_compat.py` áp dụng đúng 4 bản vá tương thích (chạy lại nhiều lần không gây lỗi): định tuyến `FSL` vào `train_fsl_model`, đổi `.next()` sang `next()`, đọc `LOCAL_RANK` cho `torchrun`, và mở LMDB với `lock=False` trên ổ chỉ đọc.
- Kiểm nhanh cài đặt và toàn bộ unit test của nhóm:

```bash
pytest -p no:cacheprovider seminar2/data/test_synthaspoof.py seminar2/eval/test_metrics.py seminar2/models/test_fsl_core.py seminar2/test_train_synthaspoof.py -v
```

## 4. Cách tải và chuẩn bị dữ liệu

**Cam kết quyền riêng tư và bản quyền:** Kho GitHub không chứa bất kỳ ảnh sinh trắc, tệp trọng số lớn hay khóa API nào. Trọng số thử nghiệm (31 file kèm `SHA256SUMS.txt`) được lưu tại GitHub Release `checkpoints-nuaa-20261113`.

| Bộ dữ liệu | Nguồn và giấy phép | Vai trò và cách chuẩn bị |
|---|---|---|
| **OULU-NPU, CASIA-FASD, MSU-MFSD** | Bản rút gọn trên Kaggle: `mizaku/oulu-npu-test`, `minhnh2107/casiafasd`, `minhtranv/msu-mfsd-processed-into-frames`. Theo điều khoản của tác giả: OULU-NPU và MSU-MFSD dùng cho nghiên cứu, học thuật phi thương mại; CASIA-FASD dùng cho nghiên cứu và giáo dục. Nhóm chỉ dùng trong đồ án này, không phát tán lại, không đưa ảnh lên kho | Giao thức OCIM (mỗi bộ làm bộ đích một lần), NUAA thay cho Replay-Attack. Ảnh khuôn mặt đã cắt, `256x256`; 15% số video của mỗi bộ nguồn làm tập kiểm định. Bản đầy đủ của các bộ này chuẩn hóa bằng `seminar2/data/prepare_ocim.py`. |
| **SynthASpoof** (103.797 ảnh PNG sạch, 25.000 ID tổng hợp) | Fang et al. (CVPRW 2023), CC BY-NC-SA 4.0; bản sạch lưu riêng tư trên Kaggle (`chinguyeen/bio-data-synthaspoof-fetch`, `SynthASpoof.zip` 12,37 GB, SHA-256 `08a1422c6ba0c7c9814b6f4d9531fe5e38dc05353848989e56ccb50a9498ff48`) | Bộ huấn luyện mở quy mô lớn có ảnh in và phát lại màn hình (Webcam, Samsung, iPad, Print; không có mặt nạ 3D). Nạp trực tiếp từ ZIP không cần giải nén qua `seminar2/data/synthaspoof.py` (chia **70/15/15 `train/dev/test`** theo ID, 0 trùng ID); tạo cache hộp mặt MTCNN `1,3x` (`min_prob=0.9`, ~5 MB) bằng `seminar2/data/precompute_synthaspoof_boxes.py`. |
| **NUAA Photograph Imposter** (12.614 ảnh, 15 người) | Tan et al. (ECCV 2010), nghiên cứu phi thương mại (cấm phát tán lại link tải) | Nhánh dữ liệu mở đầu tiên để kiểm tra độ ổn định nhiều seed. Ghi Google Drive ID tự xin vào file gitignore `seminar2/data/.nuaa_drive_id`, chuẩn bị bằng `seminar2/data/prepare_nuaa.py`. |
| **Unidata và Axon Labs** (137 mẫu ảnh/video, khoảng 40 người thật: 75 thật, 62 giả gồm 9 in A4, 9 in cắt rời, 24 phát lại, 20 ma-nơ-canh 3D) | Mẫu công khai phi thương mại trên Kaggle | Tập kiểm thử khác bộ dữ liệu (*cross-dataset*) để tách đánh giá theo từng loại vật giả theo ISO/IEC 30107-3. |

Danh sách đầy đủ link tải (mã gốc, trọng số, dữ liệu, trạng thái từng link) nằm ở [`docs/DOWNLOADS.md`](docs/DOWNLOADS.md). Chi tiết nguồn tải và điều khoản từng bộ nằm tại `seminar2/data/DATA_REQUESTS.md` và `seminar2/data/PUBLIC_ALTERNATIVES.md`.

## 5. Lệnh chạy dự kiến và cố định random seed

**Quy ước cố định seed:** Mã gốc đặt `seed=2022` ở lớp `AbstractDataset` (ảnh hưởng khởi tạo mô hình) và ghi đè `fixed_randomness(seed=42)` ở `AbstractEngine` (ảnh hưởng lấy mẫu, tăng cường ảnh và chọn mặt nạ DFM). Các script huấn luyện của nhóm đồng bộ cả hai điểm đặt seed theo tham số `--seed` với bộ seed cố định `2022, 2023, 2024` (chuẩn 3 seed báo cáo trung bình +/- độ lệch chuẩn; nhánh NUAA đã mở rộng 8 seed `2022..2029`). Riêng các lượt chạy OCIM dùng seed `2022, 2023, 2025` và chỉ đổi seed ở `AbstractDataset`.

### 5.1. Smoke test quy trình (không cần dữ liệu thật)
```bash
python seminar2/kaggle/build_kernel.py seminar2/kaggle/stage_smoke
kaggle kernels push -p seminar2/kaggle/stage_smoke
```

### 5.2. Huấn luyện (SynthASpoof độc lập, NUAA hoặc OCIM)
```bash
# Chạy trực tiếp 1 lệnh trên SynthASpoof (chia 70/15/15 theo ID, chọn ngưỡng trên dev, báo số trên test):
python seminar2/train_synthaspoof.py --model fsl_core --zip /path/to/SynthASpoof.zip \
  --boxes /path/to/synthaspoof_mtcnn_boxes.json.gz --require-boxes --expected-box-keys 103797 \
  --pretrained /path/to/resnet18-5c106cde.pth --steps 4000 --val-every 500 --seed 2022 --out-dir tmp/fsl_core_s2022
# Đổi --model sang erm (ResNet-18 baseline), fsl_official, fsl_ablation_base hoặc fsl_improved; lặp với --seed 2022 2023 2024.

# Huấn luyện 1 seed trên NUAA (FSL hoặc baseline công bằng ResNet-18 "erm"):
python seminar2/kaggle/build_kernel.py seminar2/kaggle/stage_fsl_2022 --nuaa --cpu \
  --only-seed 2022 --only-model fsl --owner <kaggle-owner> --slug biometrics-s2-nuaa-fsl-2022
kaggle kernels push -p seminar2/kaggle/stage_fsl_2022

# Huấn luyện theo từng giao thức OCIM (P trong M, C, I, O) với 3 seed 2022, 2023, 2025:
python seminar2/kaggle/build_kernel.py seminar2/kaggle/stage_full_M --protocol M \
  --data <owner>/<private-ocim-dataset> --slug biometrics-s2-full-m --seed 2022
kaggle kernels push -p seminar2/kaggle/stage_full_M
```

### 5.3. Đánh giá 5 chỉ số chuẩn và xuất đường cong ROC / DET
```bash
python seminar2/eval/metrics.py \
  --crossdata seminar2/results/crossdata_allseeds_20261113/crossdata_results.json \
  --threshold 0.5 \
  --json-out tmp/eval_summary.json \
  --plot-dir tmp/eval_plots
```
Lệnh trên tính đủ 5 nhóm chỉ số (AUC gộp và theo từng loại tấn công, HTER tại ngưỡng cố định tách riêng với test-EER lạc quan, TAR@FAR 5% và 1%, worst-case APCER, BPCER và ACER với APCER xấu nhất theo ISO/IEC 30107-3, kiểm định bootstrap 2 tầng theo cả seed và mẫu) và xuất trực tiếp 3 biểu đồ PNG 300 DPI (`roc_models_comparison.png`, `det_models_comparison.png`, `roc_per_attack_species.png`). Tổng hợp nhiều seed sau huấn luyện bằng `python seminar2/eval/aggregate_runs.py <run_dirs...> --split test --plot-dir tmp/agg_plots`.

Đo độc lập tham số, GFLOPs và độ trễ suy luận của mô hình FSL (kèm đối chiếu khi bỏ `dec_block2..3` lúc suy luận):
```bash
python analysis/fsl_cost.py docs/UniDefense
```

Đo cùng một cách tham số, GFLOPs và độ trễ CPU (lô 1 ảnh) của mọi mô hình trong kế hoạch, và chi phí so khớp 1:N của bộ xác thực khuôn mặt:
```bash
python analysis/model_cost.py --out analysis/results/model_cost_20261217.json
python seminar2/demo/verify.py --bench 10 100 1000 10000 100000 --json-out analysis/results/match_1toN_20261217.json
```

Đường tái lập nhanh cho người chấm (CPU, không cần dữ liệu có giấy phép, khoảng 4 phút): `python seminar2/repro/run_smoke_e2e.py`; tính lại các bảng NUAA và khác bộ từ JSON đã commit: `python seminar2/repro/recompute_from_release.py` (xem `seminar2/repro/eval_from_release.md`).

### 5.4. Chạy demo (Web LiveCheck và dòng lệnh)
```bash
# Kiểm nhanh API (tự tải & kiểm SHA-256 checkpoint v1_fsl_best_s2022.bin từ Release):
python seminar2/demo/run_demo.py --check

# Mở giao diện web LiveCheck tại http://127.0.0.1:8000 (hỗ trợ ảnh tải lên và webcam):
python seminar2/demo/run_demo.py --device auto

# Demo dòng lệnh trên webcam hoặc thư mục ảnh:
python seminar2/demo/infer.py --repo docs/UniDefense --ckpt v1_fsl_best_s2022.bin --webcam 0
```

### 5.5. Biên dịch báo cáo LaTeX (Seminar 1 và Seminar 2)
```bash
# Báo cáo Seminar 2 (3 lượt để ổn định mục lục và tham chiếu):
cd seminar2/report && pdflatex main && pdflatex main && pdflatex main
```

## 6. Trạng thái hiện tại và các việc còn lại

Phân công chi tiết theo người: `seminar2/TASKS.md`. Nhật ký chi tiết: `STATE.md`.

| Hạng mục | Trạng thái (30/12/2026) | Việc còn lại |
|---|---|---|
| Đọc hiểu mã gốc `UniDefense`, 4 bản vá, smoke test Kaggle T4 | **Hoàn tất** (`seminar2/results/smoke_20261111/`) | Không |
| Kiểm thử tự động (K1) | **Hoàn tất**: 51/51 + 6/6 trên Kaggle CPU sạch, submodule ở `6213c4e`, 0 skip (`seminar2/lanes/kiet/tests/`) | Chạy lại ở commit nộp cuối |
| Nhánh NUAA (8 seed FSL vs ResNet-18, ablation 8 seed) và khác bộ (6 seed Unidata/Axon) | **Hoàn tất**; ROC/DET khác bộ đã xuất vào `final/report/figures/` | Không; kiểm trùng người ở `seminar2/results/nuaa_split_audit_20261220/` |
| `SynthASpoof` (FSL và ResNet-18, 3 seed) | **Chạy xong** (`seminar2/lanes/minh/e1/`) | Đưa vào báo cáo đồ án |
| Giao thức OCIM: FSL, FSL tắt DFM, ResNet-18 và 10 phương pháp so sánh | **Chạy xong** 4 lần chia x 3 seed, đã tổng hợp (`seminar2/results/ocim_20261230/RESULTS.md`); mã ở `seminar2/ocim/` | Đưa vào báo cáo đồ án |
| Cắt bỏ thành phần, SIM theo từng ảnh, bản gọn nhẹ trên `SynthASpoof` | **Chạy xong** (`seminar2/lanes/minh/k3/`, `h3/`, `e3/`) | Đưa vào báo cáo đồ án |
| Chi phí mô hình | **Đo xong** (`analysis/results/model_cost_20261217.json`): FSL 12,02M / 6,42 GFLOPs / 76,1 ms CPU; bản cải tiến 7,87M / 4,81 GFLOPs / 53,1 ms | Đo trên GPU nếu cần |
| Demo LiveCheck | PAD + đăng ký, xác thực 1:1, định danh 1:N (`seminar2/demo/README_VERIFY.md`) | Hoàn thiện video demo (kịch bản: `seminar2/lanes/quy/script.md`) |
| Đường tái lập cho TA | `seminar2/repro/` (smoke CPU không cần dữ liệu, tính lại bảng từ JSON đã commit) | Chạy lại ở commit nộp cuối |
| Báo cáo Seminar 2 (`seminar2/report/main.tex`) | Bản đầy đủ, 6 trang nội dung, build 0 lỗi | Nộp trước **31/12/2026 23:59** |
| Báo cáo Đồ án (`final/report/`) | Khung đủ R1-R5, 25 trang; ô đỏ [CẦN BỔ SUNG] cho số chưa có | Điền số còn thiếu; ký phân công; nộp trước **15/01/2027 23:59** |

## 7. Phân công thành viên

Mỗi thành viên thực hiện commit bằng tài khoản GitHub cá nhân tương ứng phần phụ trách (không viết lại lịch sử commit của kho mã):

| Thành viên | MSSV | Tài khoản GitHub | Phụ trách chính (Seminar 2 và Đồ án cuối kỳ) | Tỷ lệ đóng góp |
|---|---|---|---|---|
| Phạm Phú Hòa (Trưởng nhóm) | 23122030 | `PhamPhuHoa-23` | Quản lý kho mã, chạy FSL và các phương pháp so sánh trên giao thức OCIM, tổng hợp báo cáo, nộp bài | 20% |
| Huỳnh Trung Kiệt | 23122039 | `trungkiet2005` | Chuẩn hóa độ đo sinh trắc ISO/IEC 30107-3, đo chi phí mô hình (`analysis/fsl_cost.py`), kiểm tra chéo và hỗ trợ kịch bản demo | 20% |
| Đào Sỹ Duy Minh | 23122041 | `technoob05` | Đọc hiểu chuyên sâu mã nguồn gốc (`model/fsl.py`, `ocim_engine.py`), bảng đối chiếu công thức, thiết lập thực nghiệm và tổng hợp báo cáo | 20% |
| Trần Chí Nguyên | 23122044 | `chisngyen` | Đường ống dữ liệu mở `SynthASpoof` không rò rỉ ID, bộ đánh giá 5 chỉ số + ROC/DET (`seminar2/eval/`), nâng cấp web demo LiveCheck và hướng cải tiến miền tần số | 20% |
| Nguyễn Lâm Phú Quý | 23122048 | `NLPQuy` | Kiểm chứng hạn chế và thí nghiệm ablation/cross-dataset, tài liệu tham khảo IEEE, biên tập và quay dựng video demo cuối kỳ | 20% |
