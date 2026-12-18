# Lane Kiệt: cắt bỏ thành phần trên mã gốc (TASKS.md bản 2)

Người phụ trách: Huỳnh Trung Kiệt (23122039, `trungkiet2005`). Mọi sản phẩm của lane nằm trong thư mục này.

| Thư mục / tệp | Nội dung | Bước |
|---|---|---|
| `tests/` | Log pytest trên Kaggle CPU sạch (`pytest.log`, `pytest_ablation_switches.log`, `env.txt`, `README.md`) | K1 |
| `patches/ablation_switches.py`, `patches/test_ablation_switches.py` | Bản vá thêm công tắc tắt DFM và tắt SIM vào `docs/UniDefense/model/fsl.py`, kèm test | K2 |
| `ablation/PREREG.md` | Đăng ký trước cho K3 (đọc cả mục Amendment cuối tệp) | K3 |
| `ablation/smoke/` | Smoke 200 bước cho 4 cấu hình cắt bỏ | K2 |
| `ablation/DESIGN_CHECK.md` | Kiểm thiết kế K3 trước khi chạy full: độ nhạy theo số seed, quy tắc quyết định báo sai trên NUAA, ba lựa chọn cho Hòa | K3 |
| `ablation/aggregate_k3.py`, `ablation/test_aggregate_k3.py` | Tổng hợp K3: ghép mẫu theo khóa, có NUAA, tách Unidata/Axon theo ảnh và video, khoảng t theo seed | K4 |
| `ablation/null_sim.py`, `ablation/null_sim_result.txt` | Mô phỏng tỷ lệ báo sai của các quy tắc quyết định | K3 |
| `bonus/pseudo_domain/smoke/` | Smoke 200 bước của đề xuất, trong đó có lượt `fsl_official` đầy đủ làm đối chứng (dùng làm smoke cho cấu hình `full`) | K2 |
| `number_audit.md` | Kiểm từng con số trong `seminar2/report/main.tex` với tệp nguồn | K4 |
| `MSG_HOA.md` | Thời gian đo được và số lượt chạy, gửi Hòa để xin chạy full | K2 → K3 |
| `RUN.md` | Đúng các lệnh đã chạy | |
| `HANDOVER.md` | Bàn giao các việc ngoài phần được giao (issue #2, mục 1) | |
| `RESULT.md` | Kết luận một trang | |
| `bonus/pseudo_domain/` | Đề xuất cải tiến (bộ ba bất đối xứng theo miền giả), mã, test, bản sao script huấn luyện có cờ riêng `train_pd.py`; đầu vào cho H3 của Hòa | thêm |

## Phần Kiệt làm trước khi có TASKS.md bản 2 (nằm ngoài lane, đã push trước 16:29 ngày 17/12)

Các tệp này do Kiệt tạo, không thuộc lane nào khác; để nguyên chỗ cũ vì đã có tệp khác tham chiếu tới:

- `seminar2/kaggle/synth/`: công cụ build, smoke, launch và kéo kết quả kernel Kaggle cho SynthASpoof (dùng cho K1, K2, K3).
- `analysis/model_cost.py`, `analysis/results/model_cost_20261217.json`, `analysis/results/match_1toN_20261217.json`: tham số, GFLOPs, độ trễ CPU của mọi mô hình; chi phí so khớp 1:N.
- `seminar2/posthoc/`, `seminar2/results/posthoc_20261217/`: nghiên cứu hậu kiểm (hiệu chỉnh ngưỡng theo ảnh đăng ký, AdaBN, điểm một lớp) trên checkpoint NUAA có sẵn.
- `seminar2/demo/verify.py` và phần đăng ký, xác thực 1:1, định danh 1:N trong LiveCheck; `seminar2/repro/` (smoke CPU cho người chấm).
- `final/report/`: khung báo cáo đồ án (để Hòa dùng ở bước gộp).
- Các sửa đổi trước 16:29 trên tệp dùng chung (`README.md`, `seminar2/report/main.tex`, `seminar2/train_synthaspoof.py` cờ `--disable-dfm/--disable-sim/--run-tag`): xem `git log --author=trungkiet2005`. Từ bản 2 trở đi Kiệt không sửa tệp dùng chung nữa.
