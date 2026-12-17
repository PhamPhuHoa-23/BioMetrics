# Bộ 5 chỉ số đánh giá thống nhất (`seminar2/eval/`)

Module chấm chuẩn cho mọi thực nghiệm sắp tới (OCIM, SynthASpoof, SiW-Mv2 và kiểm tra chéo), khắc phục 3 điểm yếu đã ghi nhận ở bộ chấm gốc của `UniDefense` (`threshold='auto'` chọn trên tập test, chọn checkpoint trên tập test, và chỉ báo `APCER` gộp).

## 5 chỉ số bắt buộc
1. **AUC:** `roc_auc_exact` (gộp toàn bộ và tách riêng từng loại tấn công `per_attack_auc`).
2. **HTER tại ngưỡng tập `dev`:** chọn ngưỡng bằng `select_dev_threshold` (mặc định EER trên `dev`, xử lý an toàn khi `EER = 0` không bị `NaN`), áp cố định lên tập test. `HTER@test-EER` được tách riêng trong khóa `table1_parity_optimistic` chỉ dùng khi đối chiếu ngang Bảng 1 bài báo.
3. **Điểm vận hành `TPR @ FPR = 5%` và `1%`:** dùng chặn chặt `FPR <= target`, báo đồng thời tỷ lệ chấp nhận người thật tại mức lọt giả `5%/1%` (`tpr_at_fpr_5pct`, `tpr_at_fpr_1pct`) và tỷ lệ bắt giả tại mức chặn nhầm người thật `5%/1%` (`spoof_tpr_at_bpcer_5pct`, `1pct`). Theo đúng thuật ngữ ISO/IEC 30107-3, module báo thêm `BPCER@APCER = 5%` và `1%` (khóa `bpcer_at_apcer_5pct`, `bpcer_at_apcer_1pct`, trong khối `iso_30107_3` có thêm bí danh `bpcer20`, `bpcer100`; hàm `bpcer_at_apcer`). Đây là cùng điểm vận hành với `TAR@FAR` nhìn từ phía người thật: `BPCER20 = 1 - TAR@FAR5%` khi không có điểm trùng tại ngưỡng. Các khóa `TAR@FAR` cũ được giữ nguyên để không phá mã đọc kết quả cũ.
4. **Chuẩn ISO/IEC 30107-3:** `APCER` tách riêng theo từng loại vật giả (`per_attack_apcer`), giá trị xấu nhất `worst_case_apcer` kèm tên loại tệ nhất `worst_attack_type`, `BPCER`, và `ISO ACER = (worst_case_apcer + BPCER) / 2`.
5. **Chi phí mô hình:** `measure_model_cost` đo số tham số (`params_m`), `gflops` và độ trễ trung vị `ms/ảnh` trên CPU/GPU.

Kèm thống kê ghép cặp nhiều seed (`paired_bootstrap_ci` và bootstrap hai tầng theo cả seed lẫn mẫu ảnh `paired_cluster_bootstrap_ci`) cùng script tổng hợp nhiều lần chạy `seminar2/eval/aggregate_runs.py` (tạo bảng từng seed, trung bình +/- SD và biểu đồ ROC/DET gộp nhiều seed).

## Cách dùng nhanh

Chạy thử trên file kết quả khác bộ hiện có (6 seed) và xuất biểu đồ đường cong ROC, DET và ROC theo từng loại tấn công (300 DPI PNG):

```bash
python seminar2/eval/metrics.py \
  --crossdata seminar2/results/crossdata_allseeds_20261113/crossdata_results.json \
  --threshold 0.5 \
  --plot-dir tmp/eval_plots
```

Các hàm vẽ đồ thị độc lập nằm trong `seminar2/eval/plots.py` (`compute_roc_det_curves`, `plot_roc_curves`, `plot_det_curves`, `plot_crossdata_curves`).

Chạy bộ kiểm thử đơn vị:

```bash
pytest seminar2/eval/test_metrics.py -v
```
