# Kết quả Lane Nguyên (N1 - N4): Dữ liệu `SynthASpoof` và đánh giá chéo miền 30 checkpoint `NUAA`

Bản tổng hợp một trang sẵn sàng cho bước gộp báo cáo (`H4`). Mọi con số được sinh trực tiếp từ các tệp nguồn trong thư mục này (xem lệnh chạy lại tại `RUN.md`).

---

## 1. N1: Kiểm tra tệp hộp mặt MTCNN `1,3x` và bộ nạp `--require-boxes`

Nguồn: `box_check.log`, `box_check.json` (tệp `synthaspoof_mtcnn_boxes.json.gz`, SHA-256 `93fa321b...23a49775`).

- **Đủ khóa và đúng cấu trúc:** `103.797 / 103.797` khóa hợp lệ, `25.000` danh tính tổng hợp, `0` hộp tọa độ lỗi.
- **Tỷ lệ dò mặt và FTA theo ISO/IEC 19795-1:** dò thấy `103.748` mặt (`99,953%`), `49` ảnh không thấy mặt (**FTA toàn bộ = `0,0472%`**): `bonafide` `2/25.000` (`0,008%`), `replay_samsung` `4/24.999` (`0,016%`), `replay_ipad` `7/24.998` (`0,028%`), `print` `4/3.800` (`0,105%`), `replay_webcam` `32/25.000` (`0,128%`).
- **Chia tập 70/15/15 tách danh tính (`split_seed=2022`):** `train` `72.620/72.654` (`17.499` ID), `dev` `15.566/15.573` (`3.751` ID), `test` `15.562/15.570` (`3.750` ID), **`0` trùng danh tính** giữa 3 tập.
- **Kiểm thử bộ nạp `--require-boxes`:** `SynthASpoofZipDataset` trả đúng tensor `(3, 256, 256)` chuẩn hóa `[-1, 1]`; lệnh `train_synthaspoof.py --require-boxes` chạy `rc=0` khi đủ khóa và **từ chối rõ ràng (`rc=1`)** ở cả 2 ca âm tính (thiếu `--boxes`, lệch `--expected-box-keys`).

---

## 2. N2: Đánh giá lại 30 checkpoint `NUAA` trên `NUAA test` và `Unidata/Axon` bằng `eval/metrics.py`

Nguồn: `reproduce_crossdata/nuaa_30ckpt_metrics.json`, `reproduce_crossdata/crossdata_30ckpt_metrics.json`, `reproduce_crossdata/metrics_cli_crossdata_05.json`, `reproduce_crossdata/parity_check.json`.

**Xác minh tính lặp lại và ghi chú giao thức:**
- `30/30` checkpoint từ Release `checkpoints-nuaa-20261113` khớp `SHA256SUMS.txt`. Phép suy luận theo lô giữ chuẩn hóa SIM từng mẫu khớp mã gốc `batch_size=1` tới `max_abs_diff = 2,35e-7`.
- **Khớp bản cũ `Unidata/Axon`:** toàn bộ `30/30` checkpoint chấm lại bằng `eval/metrics.py` khớp tuyệt đối `seminar2/results/crossdata_allseeds_20261113/RESULTS.md` và `bootstrap_ci.json` tới sai số `0,000` (ở 3 chữ số thập phân).
- **Khớp `demo_check.json` (12/11):** `v1_fsl_best_s2022.bin` khớp `0,97345` so với `0,97344` (`diff = 7,1e-6`), `HTER@0,5 = 13,31%` so với `13,29%`. Lưu ý `v2_fsl_best_s2022.bin` (bản chạy lại 14/11 sau khi sửa seed/optimizer) là checkpoint khác (`AUC = 0,9634` tại `bs=1`, cao hơn `+0,99 pp` so với `0,9535` tại `bs=96` trong lúc train, phản ánh trực tiếp sự phụ thuộc kích thước lô của SIM gốc).
- **Rò rỉ danh tính và thiếu `dev` của `NUAA` gốc:** danh sách `NUAA` chính thức chỉ có `train` (`3.491` ảnh, `9` người `0001..0009`) và `test` (`9.123` ảnh), **không có tập `dev`**, nên ngưỡng không nhìn `test` được chọn tại EER của `NUAA train`. Đồng thời `test` trùng `3/9` đối tượng `client` (`0004, 0006, 0007`) và cả `9/9` đối tượng `imposter` (`0001..0009`) với `train`; bảng dưới báo riêng cả tập con **chỉ gồm đối tượng chưa gặp (`0010..0016`, `4.203` ảnh)**.

### Bảng 1. Kết quả 30 checkpoint trên `NUAA test` (`9.123` ảnh) và tập con chưa gặp (`4.203` ảnh)

| Nhánh (số seed) | Ngưỡng EER `train` TB | `NUAA test` AUC (đủ `9.123`) | HTER @ `train EER` (APCER / BPCER) | HTER @ `0,5` | TAR @ FAR 5% / 1% | `NUAA test` chưa gặp (`4.203`) AUC |
|---|---:|---:|---:|---:|---:|---:|
| `FSL best` (6) | `0,064` | `0,9697 +/- 0,0074` | `5,83%` (`11,1%` / `0,6%`) | `12,88%` | `82,5%` / `17,7%` | `0,9328 +/- 0,0166` |
| `ResNet-18 best` (6) | `0,129` | `0,9798 +/- 0,0103` | `10,55%` (`18,4%` / `2,7%`) | `15,42%` | `85,6%` / `58,6%` | `0,9663 +/- 0,0196` |
| `FSL final` (6) | `0,254` | `0,8952 +/- 0,0754` | `16,86%` (`22,4%` / `11,4%`) | `19,37%` | `50,3%` / `15,6%` | `0,8339 +/- 0,0696` |
| `ResNet-18 final` (6) | `0,362` | `0,9303 +/- 0,0572` | `15,23%` (`22,5%` / `8,0%`) | `15,89%` | `61,5%` / `34,0%` | `0,8997 +/- 0,0668` |
| `FSL K=4 best` (3) | `0,319` | `0,9779 +/- 0,0145` | `8,00%` (`15,8%` / `0,2%`) | `13,24%` | `85,7%` / `45,2%` | `0,9629 +/- 0,0212` |
| `FSL K=4 final` (3) | `0,286` | `0,9209 +/- 0,0397` | `13,24%` (`20,6%` / `5,9%`) | `14,38%` | `47,3%` / `5,5%` | `0,8358 +/- 0,0644` |

- **Bootstrap ghép cặp 2 tầng (`FSL - ResNet-18`, 6 seed) trên `NUAA test`:** với `best`, `ResNet-18` cao hơn `FSL` có ý nghĩa về AUC ở cả toàn tập (`dAUC = -0,0101`, CI 95% `[-0,0186, -0,0004]`, `FSL` thắng `1/6`) lẫn tập đối tượng chưa gặp (`dAUC = -0,0335`, CI 95% `[-0,0469, -0,0202]`, `FSL` thắng `0/6`). Với `final`, trên đối tượng chưa gặp `FSL` cũng thấp hơn (`dAUC = -0,0658`, CI 95% `[-0,1329, -0,0094]`). Ngược lại, ở ngưỡng `train EER`, `FSL best` giữ HTER thấp hơn (`5,83%` so với `10,55%`) do phân bố điểm người thật nén sát `0`.

### Bảng 2. Kết quả 30 checkpoint chéo miền `Unidata/Axon` (`137` mẫu, tách 4 loại tấn công)

| Nhánh (số seed) | AUC gộp | Ảnh in A4 (`n=9`) | Cắt rời (`n=9`) | Phát lại (`n=24`) | Ma-nơ-canh 3D (`n=20`) | HTER @ `0,5` (BPCER / wAPCER) | HTER @ `train EER` (BPCER / ISO-ACER) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `FSL best` (6) | `0,475 +/- 0,014` | `0,879` | `0,568` | `0,606` | `0,095` | `44,5%` (`6,2%` / `100%`) | `43,4%` (`25,8%` / `62,9%`) |
| `ResNet-18 best` (6) | `0,521 +/- 0,038` | `0,912` | `0,609` | `0,669` | `0,127` | `43,2%` (`6,2%` / `100%`) | `41,0%` (`15,8%` / `57,9%`) |
| `FSL final` (6) | `0,489 +/- 0,018` | `0,854` | `0,653` | `0,626` | `0,086` | `44,0%` (`3,1%` / `100%`) | `42,8%` (`12,4%` / `56,2%`) |
| `ResNet-18 final` (6) | `0,512 +/- 0,054` | `0,869` | `0,559` | `0,650` | `0,164` | `42,8%` (`5,8%` / `100%`) | `44,3%` (`12,2%` / `56,1%`) |
| `FSL K=4 best` (3) | `0,488 +/- 0,003` | `0,906` | `0,618` | `0,623` | `0,080` | `44,2%` (`9,3%` / `100%`) | `44,6%` (`20,9%` / `60,4%`) |
| `FSL K=4 final` (3) | `0,489 +/- 0,027` | `0,896` | `0,568` | `0,645` | `0,081` | `44,1%` (`4,9%` / `100%`) | `40,3%` (`5,8%` / `52,9%`) |

- **Bootstrap ghép cặp 2 tầng trên `Unidata/Axon` (`FSL - ResNet-18`, 6 seed):** `best` gộp `dAUC = -0,0459`, CI 95% `[-0,0942, -0,0046]` (`FSL` thắng `0/6`, thua rõ nhất ở `replay_screen` `-0,0636`, CI `[-0,1215, -0,0087]`); `final` gộp `dAUC = -0,0229`, CI `[-0,0909, +0,0427]` (không phân biệt được).
- **Lỗ hổng ISO/IEC 30107-3 và hiệu ứng lẫn định dạng:** `worst-case APCER` đạt **`100,0%`** ở mọi cấu hình và mọi ngưỡng (rơi vào `mask_3d_mannequin` và `print_cutout`), kéo `BPCER20` lên `97,1% - 99,1%` (`TAR@FAR=5%` chỉ `0,9% - 2,9%`). Lưu ý khi kiểm tách nguồn/định dạng: trên `Unidata`, khung cắt từ video `.mp4` người thật có điểm giả trung bình cao hơn ảnh selfie `.jpg` ở `6/6` seed của `FSL`, và khi chỉ tính trong cùng nguồn `.mp4` (`unidata_antispoofing`), AUC tăng lên `0,625 +/- 0,037` (`FSL`) và `0,669 +/- 0,044` (`ResNet-18`).

---

## 3. N3: Biểu đồ đã xuất (`seminar2/lanes/nguyen/figures/`)

Đủ 3 loại biểu đồ ở độ phân giải 300 DPI (đã kiểm soát không chồng chữ, không chứa ảnh mặt người):
1. **ROC tách theo 4 loại tấn công:** `figures/roc_per_attack_fsl_vs_erm.png` (so sánh song song `FSL` vs `ResNet-18` trung bình 6 seed + từng seed mờ), kèm đầu ra gốc `figures/from_metrics_cli/roc_models_comparison.png`, `roc_per_attack_species.png`.
2. **DET thang chuẩn probit:** `figures/det_nuaa_vs_crossdata.png` (đối chiếu trực tiếp `NUAA test` với `Unidata/Axon`), kèm `figures/from_metrics_cli/det_models_comparison.png`.
3. **Phân bố điểm (`p_spoof`):** `figures/score_distribution_crossdata.png` (tách 5 nhóm mẫu + 2 đường ngưỡng `0,50` và `train EER` + nhãn `AUC`/`APCER`) và `figures/score_distribution_nuaa.png` (phân bố điểm `NUAA test`).

---

## 4. Kết luận ngắn

1. Hộp mặt MTCNN `1,3x` (`103.797` khóa, FTA `0,0472%`) và cơ chế bảo vệ `--require-boxes` đã được kiểm chứng đầy đủ, không rò rỉ danh tính.
2. Toàn bộ `30/30` checkpoint `NUAA` tái lập khớp hoàn toàn bản báo cáo cũ trên `Unidata/Axon`; bổ sung chấm trực tiếp trên `NUAA test` cho thấy tách đối tượng chưa gặp làm lộ rõ mức sụt của `FSL` (`-3,69 pp` ở `best`, `-6,13 pp` ở `final`), còn chéo miền sang vật giả chưa gặp (đặc biệt ma-nơ-canh 3D) khiến cả `FSL` và `ResNet-18` đạt `worst-case APCER = 100%` ngay cả khi dùng ngưỡng `train EER`.
