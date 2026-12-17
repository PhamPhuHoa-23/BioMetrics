# Hướng dẫn tái lập Lane Nguyên (N1 - N4)

Thư mục này chứa toàn bộ mã nguồn, nhật ký kiểm tra, bảng số liệu và hình vẽ cho phần việc **N1 - N4** trong `seminar2/TASKS.md` (dữ liệu `SynthASpoof` + đánh giá chéo miền 30 checkpoint `NUAA` trên `NUAA test` và `Unidata/Axon`).

Mọi lệnh bên dưới chạy từ **thư mục gốc kho mã** (`BioMetrics/`). Không cần huấn luyện lại mô hình.

---

## 0. Môi trường và dữ liệu đầu vào (ngoài Git)

1. Cài đặt gói theo `requirements.txt` (Python >= 3.10, PyTorch, OpenCV, `facenet-pytorch`, `timm`, `matplotlib`, `scipy`, `numpy`).
2. Chuẩn bị 3 đầu vào ngoài Git (không đưa ảnh sinh trắc hay trọng số lớn vào kho mã):
   - **Hộp mặt MTCNN `SynthASpoof`** (`synthaspoof_mtcnn_boxes.json.gz`, đủ `103.797` khóa; SHA-256: `93fa321bcfbc51628884514e440363f8aa81ee2e03bc84d1515246ee23a49775`).
   - **30 checkpoint `NUAA`** tải từ GitHub Release `checkpoints-nuaa-20261113` (kèm `SHA256SUMS.txt`):
     ```bash
     gh release download checkpoints-nuaa-20261113 -D <CKPT_DIR>
     ```
   - **Bộ `NUAA Photograph Imposter` (`Detectedface`)** tải trực tiếp từ trang chính thức của ĐH Nam Kinh (theo điều khoản phi thương mại, không chia sẻ lại đường dẫn tải trong kho mã). Đặt đường dẫn chứa `client_train_face.txt`, `client_test_face.txt`, `imposter_train_face.txt`, `imposter_test_face.txt`, `ClientFace/`, `ImposterFace/` là `<NUAA_DIR>`.

---

## N1. Kiểm file hộp mặt MTCNN (`103.797` khóa) và bộ nạp `--require-boxes`

Chạy kiểm tra toàn bộ `103.797` khóa (kiểu dữ liệu, tọa độ hộp, FTA theo ISO/IEC 19795-1 cho từng loại tấn công, chia 70/15/15 tách danh tính với `seed=2022` kiểm 0 trùng ID), kèm kiểm thử dương tính và âm tính cho `SynthASpoofZipDataset` và `seminar2/train_synthaspoof.py --require-boxes`:

```bash
python seminar2/lanes/nguyen/check_boxes.py \
    --boxes <PATH_TO>/synthaspoof_mtcnn_boxes.json.gz \
    --expected-keys 103797 \
    --log-out seminar2/lanes/nguyen/box_check.log \
    --json-out seminar2/lanes/nguyen/box_check.json
```

Nếu máy có sẵn tệp `SynthASpoof.zip` đầy đủ (12,37 GB), thêm cờ `--zip <PATH_TO>/SynthASpoof.zip` để đối chiếu trực tiếp 1-đối-1 toàn bộ khóa ảnh bên trong tệp nén.

**Sản phẩm đầu ra:** `seminar2/lanes/nguyen/box_check.log`, `seminar2/lanes/nguyen/box_check.json`.

---

## N2. Đánh giá lại 30 checkpoint NUAA trên `NUAA test` và `Unidata/Axon` bằng `eval/metrics.py`

### 2a. Chạy lệnh chuẩn của bộ đánh giá `seminar2/eval/metrics.py` trên `Unidata/Axon` (`ngưỡng 0,5`, xuất sẵn 3 hình cơ bản)

```bash
python seminar2/eval/metrics.py \
    --crossdata seminar2/results/crossdata_allseeds_20261113/crossdata_results.json \
    --threshold 0.5 \
    --json-out seminar2/lanes/nguyen/reproduce_crossdata/metrics_cli_crossdata_05.json \
    --plot-dir seminar2/lanes/nguyen/figures/from_metrics_cli
```

### 2b. Chấm trực tiếp cả 30 checkpoint bằng mã gốc `docs/UniDefense` trên `NUAA train/test` (`9.123` ảnh) và đánh giá lại `Unidata/Axon` theo cả ngưỡng EER `NUAA train` lẫn ngưỡng `0,5`

```bash
python seminar2/lanes/nguyen/eval_nuaa_and_crossdata.py \
    --ckpt-dir <CKPT_DIR> \
    --nuaa-dir <NUAA_DIR> \
    --unidefense-repo docs/UniDefense \
    --crossdata-json seminar2/results/crossdata_allseeds_20261113/crossdata_results.json \
    --democheck-json seminar2/results/democheck_20261112/demo_check.json \
    --old-bootstrap-json seminar2/results/crossdata_allseeds_20261113/bootstrap_ci.json \
    --out-dir seminar2/lanes/nguyen/reproduce_crossdata \
    --batch-size 128 \
    --device auto
```

**Lưu ý giao thức:**
- Trước khi chấm hàng loạt, script tự xác minh `30/30` mã băm `SHA256SUMS.txt` và xác minh toán học rằng phép chạy theo lô (chuẩn hóa SIM theo từng mẫu) trùng khớp với mã gốc `batch_size=1` (`infer.spoof_prob`) với sai số tuyệt đối tối đa `< 1e-5`.
- Bộ `NUAA` chính thức chỉ có `train` (`3.491` ảnh) và `test` (`9.123` ảnh), không có tập `dev` riêng; do đó script dùng ngưỡng EER trên `NUAA train` làm ngưỡng không nhìn tập `test` (khớp quy ước `demo_check_main.py`), đồng thời báo riêng tập con `NUAA test` chỉ gồm đối tượng chưa xuất hiện ở `train` (`0010..0016`, `4.203` ảnh).

**Sản phẩm đầu ra trong `seminar2/lanes/nguyen/reproduce_crossdata/`:**
- `metrics_cli_crossdata_05.json`: bảng 5 chỉ số xuất trực tiếp từ CLI `eval/metrics.py`.
- `nuaa_30ckpt_metrics.json`: kết quả 30 checkpoint trên `NUAA test` (toàn tập và tách đối tượng chưa gặp) ở ngưỡng `train EER` và `0,5`.
- `crossdata_30ckpt_metrics.json`: đánh giá lại 30 checkpoint trên `Unidata/Axon` ở cả `0,5` và ngưỡng `train EER` từng checkpoint, kèm bootstrap ghép cặp 2 tầng và kiểm tra lẫn định dạng ảnh/video.
- `parity_check.json`: đối chiếu số liệu mới với `seminar2/results/crossdata_allseeds_20261113/RESULTS.md` và `bootstrap_ci.json`.
- `nuaa_plot_scores.json.gz`: điểm trung bình và theo seed trên `NUAA test` phục vụ bước vẽ hình N3.

---

## N3. Xuất đủ 3 loại biểu đồ (ROC, DET, phân bố điểm) tách theo loại tấn công

Bước 2a ở trên đã tạo 3 hình trực tiếp từ `eval/metrics.py --plot-dir` trong `seminar2/lanes/nguyen/figures/from_metrics_cli/`. Chạy tiếp script vẽ so sánh FSL vs ResNet-18 và phân bố điểm không chồng chữ:

```bash
python seminar2/lanes/nguyen/plot_figures.py \
    --crossdata-json seminar2/results/crossdata_allseeds_20261113/crossdata_results.json \
    --crossdata-metrics seminar2/lanes/nguyen/reproduce_crossdata/crossdata_30ckpt_metrics.json \
    --nuaa-scores seminar2/lanes/nguyen/reproduce_crossdata/nuaa_plot_scores.json.gz \
    --out-dir seminar2/lanes/nguyen/figures
```

**Sản phẩm đầu ra trong `seminar2/lanes/nguyen/figures/` (300 DPI, không chứa ảnh mặt người):**
- **ROC:** `roc_per_attack_fsl_vs_erm.png` (so sánh FSL và ResNet-18 tách 4 loại tấn công), kèm `from_metrics_cli/roc_models_comparison.png`, `from_metrics_cli/roc_per_attack_species.png`.
- **DET:** `det_nuaa_vs_crossdata.png` (so sánh trong miền NUAA và chéo miền Unidata/Axon trên thang probit), kèm `from_metrics_cli/det_models_comparison.png`.
- **Phân bố điểm:** `score_distribution_crossdata.png`, `score_distribution_nuaa.png`.

---

## Kiểm thử nhanh toàn bộ mã lane

```bash
pytest -q seminar2/lanes/nguyen/test_lane_nguyen.py seminar2/eval/test_metrics.py seminar2/data/test_synthaspoof.py
```
