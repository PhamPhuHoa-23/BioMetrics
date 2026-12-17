# Tính lại số liệu NUAA và khác bộ dữ liệu từ các tệp JSON đã commit

Hướng dẫn cho TA (rubric C1): tính lại các con số NUAA và cross-dataset trong báo cáo **không cần dữ liệu sinh trắc, không cần GPU, không cần huấn luyện lại**. Mọi điểm số cần thiết đã nằm trong `seminar2/results/` (không có ảnh, chỉ có điểm số và chỉ số).

## Cách nhanh: một lệnh

```bash
python seminar2/repro/recompute_from_release.py          # ghi vào tmp/recompute/
```

Script làm hai việc:

1. Lấy các thư mục kết quả **đúng như đã commit** (`git archive HEAD`, nên chỉnh sửa cục bộ không lọt vào), chạy lại script tổng hợp của chính từng thư mục trong một thư mục tạm, rồi so từng byte với tệp đã commit:

   | Script | Sinh ra | Nội dung |
   |---|---|---|
   | `seminar2/results/nuaa_seeds_20261113/aggregate.py` | `summary.json` | NUAA, 8 seed FSL và ResNet-18, 3 seed FSL K=4: HTER/AUC theo checkpoint chọn theo mã và bước cuối |
   | `seminar2/results/nuaa_ablation_20261118/aggregate.py` | `summary.json` | Ablation đăng ký trước (`fslnolf`, `fslk4`) so với FSL gốc, 8 seed |
   | `seminar2/results/crossdata_allseeds_20261113/bootstrap.py` | `bootstrap_ci.json` | AUC khác bộ (Unidata + Axon) theo từng loại tấn công, khoảng tin cậy bootstrap 2 tầng |

   Kết quả mong đợi: ba dòng `[OK ] ... byte-identical`, mã thoát 0.

2. Chạy `seminar2/eval/metrics.py` trên điểm số từng ảnh đã commit `seminar2/results/crossdata_allseeds_20261113/crossdata_results.json` (checkpoint FSL và ResNet-18 huấn luyện trên NUAA, chấm trên 137 mẫu công khai Unidata/Axon) ở ngưỡng 0,5: in bảng 5 chỉ số (AUC, HTER, TAR@FAR, BPCER20 = BPCER@APCER 5%, BPCER, worst-case APCER, ISO ACER, loại tấn công tệ nhất), ghi `tmp/recompute/crossdata_5metrics.json` và 3 hình `roc_models_comparison.png`, `det_models_comparison.png`, `roc_per_attack_species.png` trong `tmp/recompute/plots/`.

Thời gian đo trên laptop của nhóm (Ryzen 5 5500U, CPU đang bận việc khác): 1 phút 37 giây cho cả hai bước.

## Từng bước bằng tay

```bash
# 5 chỉ số + ROC/DET từ điểm số từng ảnh (khác bộ)
python seminar2/eval/metrics.py \
  --crossdata seminar2/results/crossdata_allseeds_20261113/crossdata_results.json \
  --threshold 0.5 --json-out tmp/eval_summary.json --plot-dir tmp/eval_plots

# Tổng hợp NUAA và ablation (ghi đè summary.json trong kho: sau khi chạy, `git diff --stat` phải trống)
python seminar2/results/nuaa_seeds_20261113/aggregate.py
python seminar2/results/nuaa_ablation_20261118/aggregate.py
python seminar2/results/crossdata_allseeds_20261113/bootstrap.py
git diff --stat seminar2/results
```

## Giới hạn cần biết

- **NUAA trong miền:** các tệp `nuaa_results.json` và `erm_s*.json` chỉ lưu AUC/HTER từng lần đánh giá (12 lần mỗi seed), **không lưu điểm từng ảnh**. Vì vậy từ bản phát hành chỉ tính lại được bảng HTER/AUC và độ lệch giữa các seed, không vẽ lại được ROC/DET trên tập test NUAA. Muốn có ROC/DET NUAA phải chạy lại suy luận bằng checkpoint trong GitHub Release `checkpoints-nuaa-20261113` trên ảnh NUAA (cần tự xin quyền tải NUAA, xem `seminar2/data/DATA_REQUESTS.md`).
- **Khác bộ dữ liệu:** có đủ điểm từng ảnh, nên mọi chỉ số và đường cong tính lại được hoàn toàn. Ảnh gốc Unidata/Axon không có trong kho (giấy phép phi thương mại); chỉ cần ảnh nếu muốn chấm lại từ đầu.
- Ngưỡng 0,5 trong bảng khác bộ là ngưỡng cố định, không chọn trên tập kiểm thử; các con số `test_eer` trong khối `table1_parity_optimistic` của JSON chọn ngưỡng trên chính tập kiểm thử và chỉ dùng để đối chiếu với cách báo cáo của bài báo.

## Kiểm tra toàn bộ đường ống trên dữ liệu đồ chơi

`python seminar2/repro/run_smoke_e2e.py` tạo dữ liệu khuôn mặt vẽ thủ tục theo đúng cấu trúc thư mục SynthASpoof, huấn luyện `fsl_core` và `erm` vài bước qua đúng `seminar2/train_synthaspoof.py`, chấm lại bằng `metrics.py` và vẽ ROC/DET vào `tmp/smoke_e2e/`. Đây chỉ là kiểm tra đường ống chạy được từ đầu đến cuối với seed cố định; số liệu của nó không phải kết quả tái lập. Thời gian đo ngày 17/12/2026 trên Ryzen 5 5500U, CPU, máy đang chạy việc khác: 3 phút 23 giây với mặc định (ảnh vào 128 px, 20 bước, batch 8, 174 ảnh, 40 danh tính); 9 phút 31 giây với `--image-size 256 --steps 30`.
