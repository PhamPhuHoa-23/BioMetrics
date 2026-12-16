# Seminar 2: tái lập Cao & Ma (WACV 2025): chuẩn bị cho OCIM, kết quả hiện có trên NUAA

Bài báo: J. Cao and C. Ma, "Towards generalized face anti-spoofing from a frequency shortcut view," WACV 2025.
Mã gốc: https://github.com/VISION-SJTU/UniDefense, cố định ở commit `6213c4e` (submodule `docs/UniDefense`).

## Tình trạng (cập nhật 2026-12-15)

| Hạng mục | Trạng thái |
|---|---|
| Mã gốc tải và đọc | Xong. Mô hình nằm ở `model/fsl.py`, engine ở `engine/ocim_engine.py` |
| Mã gốc chạy được như phát hành | **Không.** Xem "Lỗi của mã gốc" bên dưới; đã có bản vá |
| Quy trình huấn luyện, đánh giá chạy trên Kaggle | **Chạy được** với mã đã vá, trên Kaggle T4 (PyTorch 2.11, CUDA 13): huấn luyện 300 bước, đánh giá, test đều xong (`results/smoke_20261111`). 0,71 giây/bước, nên 8000 bước khoảng 1,6 giờ một giao thức |
| Số đo chi phí (tham số, FLOPs) | Đã chạy lại độc lập trên Kaggle T4: 6,42 GFLOPs; bỏ khối giải mã 2-3 còn 5,35, logit trùng khớp |
| Dữ liệu OCIM thật | **Chưa có.** Cần giảng viên ký giấy phép, xem `data/DATA_REQUESTS.md` |
| Tái lập Bảng 1 (HTER, AUC trên 4 giao thức) | Chờ dữ liệu |
| Dữ liệu mở thay thế | **NUAA: 8 seed mỗi mô hình** (ResNet-18 dùng đúng bộ tối ưu của FSL). Chọn checkpoint theo quy tắc của mã: FSL HTER 7,65% so với ResNet-18 7,57%; bước cuối 17,89 ± 10,15% so với 17,17 ± 10,06%, mỗi mô hình 2 seed sụp, tức ngang nhau cả về độ ổn định (3 seed đầu từng gợi ý FSL ổn định hơn; thêm seed thì không). Khoảng cách ở lần 1 (7,06% so với 12,84%) chủ yếu do baseline chưa công bằng. Ablation 8 seed (quy tắc ghi trước): bỏ loss tần số, HTER bước cuối 19,61% so với 17,89% (hiệu +1,72, khoảng tin cậy −8,48 đến 12,39); K=4 như phụ lục 13,93% (hiệu −3,96, −12,23 đến 3,62): cả hai chưa khác bản gốc, NUAA chỉ có ảnh in nên chưa kiểm được đúng ý bài báo (`results/nuaa_ablation_20261118/RESULTS.md`). Chi tiết `results/nuaa_seeds_20261113/RESULTS.md`. Checkpoint mọi lần chạy (31 file, có SHA256): GitHub Release `checkpoints-nuaa-20261113`, https://github.com/PhamPhuHoa-23/BioMetrics/releases/tag/checkpoints-nuaa-20261113 |
| Dữ liệu mở dự phòng (SynthASpoof) | **Đã sẵn sàng trên Kaggle (riêng tư, chia sẻ cho nhóm `Acc_sub`):** https://www.kaggle.com/code/chinguyeen/bio-data-synthaspoof-fetch/output (gắn vào kernel Kaggle qua `kernel_sources: ["chinguyeen/bio-data-synthaspoof-fetch"]`, file `SynthASpoof.zip` 12,37 GB gồm **103.797 ảnh PNG sạch**: 25.000 `BonaFide`, 25.000 `Webcam_ReplayAttack`, 24.999 `Samsung_ReplayAttack`, 24.998 `iPad_ReplayAttack`, 3.800 `PrintAttack`; đã lọc bỏ 103.814 file rác macOS; SHA-256 `08a1422c6ba0c7c9814b6f4d9531fe5e38dc05353848989e56ccb50a9498ff48`, giấy phép CC BY-NC-SA 4.0) |
| Kiểm tra khác bộ dữ liệu | **Xong**, 6 seed mỗi mô hình, trên mẫu Unidata và Axon (giấy phép phi thương mại, chủ sở hữu tự đăng): AUC gộp FSL 0,475 (khoảng tin cậy 95% 0,37 đến 0,58), ResNet-18 0,521; FSL không hơn ở seed nào. Ảnh in A4 0,88, phát lại 0,61, ma-nơ-canh 3D 0,10 và lọt qua 100% ở ngưỡng 0,5. Đúng cảnh báo "ROC gộp che một vật liệu" của chương 20. `results/crossdata_allseeds_20261113/RESULTS.md` |
| Thư xin dữ liệu | Soạn sẵn từng bộ trong `data/emails/` (tin nhắn cho giảng viên, TA và 5 thư tiếng Anh) |
| Slide thuyết trình | **Xong:** `slides/seminar2_slides.pdf` (27 slide nội dung + tài liệu tham khảo + phân công và khai báo AI; khung make-slides: mỗi slide một kết luận và một bằng chứng, kiểm tràn tự động) và kịch bản `slides/seminar2_script.pdf` (mốc phút, người trình bày từng phần, các bước demo, 6 câu hỏi vấn đáp). Build: `cd slides && python3 make_numbers.py && ./checkslides.sh seminar2_slides.tex` (lualatex) |
| Demo | **Web demo LiveCheck** (`demo/web/`, FastAPI + HTML/CSS/JS; tải ảnh, webcam trực tiếp, đồng hồ xác suất, ngưỡng, lịch sử, sáng/tối; khởi chạy một lệnh qua `demo/run_demo.py`, có warmup sẵn lúc bật và chọn `--device auto\|cpu\|cuda`). Đã kiểm trên Kaggle với model thật: trang và file tĩnh trả 200, 20/20 ảnh test đúng, kết quả API trùng gọi trực tiếp, khoảng 70–110 ms mỗi ảnh trên CPU, chụp màn hình bằng Chromium headless khớp (`results/webui_check_20261112/`). Kiểm dòng lệnh: `results/democheck_20261112/`. **Bộ dò mặt:** bản đầu dùng Haar (OpenCV) bỏ sót 3/6 ảnh NUAA cắt sát; đã đổi sang MTCNN có đệm viền, dò được 6/6 và gán nhãn đúng 6/6 (`results/webui_check_20261112_mtcnn/`). Webcam thật với mô hình FSL (13/11, MacBook): 10/10 khung người thật được gọi đúng, xác suất giả 0,001 đến 0,004 (`results/webcam_20261113/`); chưa thử vật giả trước webcam |
| Thử nghiệm cải tiến trên SiW-Mv2 | **Xong pilot (22/11)**, 3 seed × 3 lượt bỏ một loại tấn công (Replay, Paper, Mannequin), chạy cục bộ (`local/`): so sánh FSL gốc với các biến thể khối toán tử Fourier nhẹ 0,57M tham số thay `ResBlock2` 4,7M tham số (`results/siw_cross_spoof_pilot_20261118/RESULTS.md`, `results/siw_consensus_pilot_20261118/RESULTS.md`). Khối nhẹ đạt AUC khung hình 92,95% so với 91,88% của bản gốc (nằm trong nhiễu seed; các biến thể hiệu chỉnh cũng tương đương) |

Không số nào từ dữ liệu tổng hợp là kết quả tái lập. Dữ liệu tổng hợp chỉ để chứng minh quy trình chạy từ đầu tới cuối.

## Lỗi của mã gốc và bản vá

`patches/apply_compat.py` sửa đúng bốn chỗ, mỗi chỗ phải khớp đúng số lần dự kiến trong mã gốc:

1. **Engine OCIM không gọi hàm huấn luyện của FSL.** `engine/ocim_engine.py` luôn gọi `train_unidefense_model`.
   Hàm này đòi khóa `factorization` trong đầu ra mô hình (FSL không có) và gọi mô hình mà không truyền
   `sum_real`, `sum_fake` (FSL cần để tạo nhãn cho DFM). Hàm đúng, `train_fsl_model`, có sẵn trong
   `engine/abstract_engine.py` nhưng không nơi nào gọi. Bản vá định tuyến mô hình tên `FSL` sang hàm này.
2. `iterator.next()` không còn trong PyTorch mới, thay bằng `next(iterator)`.
3. `torch.distributed.launch` đã bỏ; `main.py` đọc rank từ biến môi trường `LOCAL_RANK` để chạy bằng `torchrun`.
4. Bộ đọc LMDB mở với `lock=False` (2 chỗ) để đọc được dataset Kaggle gắn chế độ chỉ đọc. Thêm sau lần smoke, khi
   chạy dữ liệu thật trên Kaggle.

Bằng chứng chạy thật (Kaggle T4, 2026-11-11, `results/smoke_20261111/smoke_report.json`):
- Mã gốc nguyên bản: dừng ngay bước đầu với `AttributeError: '_MultiProcessingDataLoaderIter' object has no attribute 'next'`.
- Chỉ sửa chỗ 2 và 3: vẫn dừng với `TypeError: can't multiply sequence by non-int of type 'NoneType'`, vì engine gọi
  FSL mà không truyền `sum_real`. Đây là lỗi định tuyến ở chỗ 1, không phải lỗi môi trường.
- Đủ ba chỗ đầu: huấn luyện, đánh giá, test chạy hết, không lỗi (chỗ 4 chỉ cần khi dữ liệu nằm trên ổ chỉ đọc).

## Cách mã gốc tính HTER (cần nói rõ khi so với bài báo)

`utils/statistic.py`, hàm `cal_metrics(..., threshold="auto")`: ngưỡng quyết định được chọn **trên chính tập test của
miền đích**, tại điểm EER, rồi mới tính HTER. Như vậy HTER không dùng ngưỡng cố định chọn từ miền nguồn, nên lạc quan
hơn tình huống triển khai thật. Nhóm báo cáo cả HTER theo cách của mã (để so với Bảng 1) và ghi chú điều này.
Khi dữ liệu tách hoàn hảo (EER = 0), ngưỡng nội suy thành `nan` và HTER suy biến về 0,5; dữ liệu tổng hợp của smoke
gặp đúng trường hợp này (AUC 1,0, HTER 0,5), nên con số smoke không có ý nghĩa.

Khác biệt cấu hình đã ghi trong báo cáo Seminar 1: mã đặt `mc_steps: 3` (phụ lục bài báo ghi K = 4), DFM chỉ
áp dụng với xác suất 0,5 mỗi lô, mã không kèm trọng số đã huấn luyện. Lần chạy chính dùng đúng cấu hình
của mã (`model_fsl.yml`). Kernel có sẵn tùy chọn `--mc-steps 4` để chạy K = 4: nhánh NUAA đã chạy đủ 8 seed (`results/nuaa_ablation_20261118/RESULTS.md`), còn OCIM chờ dữ liệu.
Seed: mã gốc cố định seed ở hai chỗ: `seed=2022` trong bộ đọc dữ liệu (quyết định khởi tạo mô hình) và
`fixed_randomness(seed=42)` gọi sau khi dựng mô hình (quyết định lấy mẫu, tăng cường dữ liệu, mặt nạ DFM). Kernel
đổi cả hai theo `--seed`. Lần chạy NUAA ngày 11/11 mới đổi chỗ đầu (xem `results/nuaa_20261111/RESULTS.md`); lần 2 ngày 12/11 đổi cả hai (`results/nuaa_v2_20261112/`).

## Chạy lại từ đầu (người ngoài nhóm)

0. `git clone --recurse-submodules https://github.com/PhamPhuHoa-23/BioMetrics.git` (hoặc `git submodule update --init`
   nếu đã clone), rồi `python3 seminar2/patches/apply_compat.py docs/UniDefense`. Không cần dữ liệu cho bước này;
   kernel smoke (mục Chạy) kiểm cả quy trình trên dữ liệu tổng hợp.
1. Lấy đường dẫn tải NUAA Photograph Imposter từ trang chính thức của tác giả (Tan và cộng sự, ECCV 2010), đồng ý
   điều khoản nghiên cứu phi thương mại. Điều khoản cấm chia sẻ lại đường dẫn, nên repo không chứa nó: ghi ID Google
   Drive của bạn vào `seminar2/data/.nuaa_drive_id` (file này đã gitignore).
2. Huấn luyện NUAA, mỗi kernel một mô hình và một seed, chạy CPU (không tốn quota GPU, khoảng 4 giờ cho ResNet-18 và
   8 giờ cho FSL):

       for S in 2022 2023 2024 2025 2026 2027 2028 2029; do for M in fsl erm; do
         python3 seminar2/kaggle/build_kernel.py seminar2/kaggle/stage_${M}_${S} --nuaa --cpu --only-seed "$S" --only-model "$M" \
           --owner <tài khoản Kaggle> --slug biometrics-s2-nuaa-cpu-${M}-${S}
         kaggle kernels push -p seminar2/kaggle/stage_${M}_${S}
       done; done
       # FSL với K=4 như phụ lục bài báo: thêm --mc-steps 4 (nhóm chạy seed 2022 đến 2024)

   Tải output từng kernel (`kaggle kernels output <owner>/<slug> -p seminar2/results/nuaa_seeds_20261113/<slug>`),
   rồi gộp: `python3 seminar2/results/nuaa_seeds_20261113/aggregate.py` (sinh `summary.json`).
3. Thử khác bộ: tạo một Kaggle dataset riêng tư chứa các checkpoint, tên dạng `<fsl|erm|fslk4>_nuaa_<best|final>_s<seed>.bin`
   (đổi tên file trong Release: `seeds_fsl_best_s2025.bin` thành `fsl_nuaa_best_s2025.bin`, `fslk4_best_s2022.bin` thành
   `fslk4_nuaa_best_s2022.bin`), rồi:

       python3 seminar2/kaggle/build_kernel.py seminar2/kaggle/stage_crossdata --crossdata --cpu \
         --ckpt-dataset <owner>/<dataset> --owner <owner> --slug biometrics-s2-crossdata-allseeds
       kaggle kernels push -p seminar2/kaggle/stage_crossdata

   Kernel tự gắn năm bộ mẫu công khai của Unidata và Axon Labs trên Kaggle. Tải `crossdata_results.json` về
   `seminar2/results/crossdata_allseeds_20261113/` rồi chạy `bootstrap.py` trong thư mục đó (sinh `bootstrap_ci.json`).
4. Bỏ qua bước 2: tải sẵn checkpoint của nhóm từ GitHub Release `checkpoints-nuaa-20261113`
   (https://github.com/PhamPhuHoa-23/BioMetrics/releases/tag/checkpoints-nuaa-20261113), kiểm bằng `shasum -a 256 -c SHA256SUMS.txt`. Trọng số học từ NUAA, chỉ dùng cho nghiên cứu theo điều khoản NUAA.
5. Slide sinh số từ các file kết quả: `cd seminar2/slides && python3 make_numbers.py && ./checkslides.sh seminar2_slides.tex`.

## Phân công Seminar 2 và khai báo AI

Bảng phân công dưới đây chia theo phần thuyết trình, đã được nhóm xác nhận ngày 12/11/2026; tỷ lệ chia đều
như Seminar 1. Mỗi người phải trả lời được câu hỏi vấn đáp về phần mình.

| Thành viên | MSSV | Phần phụ trách (slide) | Tỷ lệ |
|---|---|---|---|
| Phạm Phú Hòa | 23122030 | Phần 3: chạy lại mã UniDefense, 4 bản vá, kernel Kaggle, kho mã | 20% |
| Huỳnh Trung Kiệt | 23122039 | Phần 1: bài toán, chương 20 (phổ Fourier, cảm biến đa phổ), đo chi phí mô hình | 20% |
| Đào Sỹ Duy Minh | 23122041 | Phần 2: phương pháp FSL (tái tạo phổ, DFM, SIM), đối chiếu mã với bài báo | 20% |
| Trần Chí Nguyên | 23122044 | Phần 4: kết quả NUAA và thử khác bộ dữ liệu, demo LiveCheck | 20% |
| Nguyễn Lâm Phú Quý | 23122048 | Phần 5: bài học, hạn chế; khung slide (make-slides), tài liệu tham khảo | 20% |

| Công cụ | Dùng cho phần nào | Cách kiểm chứng |
|---|---|---|
| Claude (Anthropic), qua Claude Code | Đọc mã UniDefense và tìm lỗi; viết bản vá, kernel Kaggle, baseline ResNet-18, script chuẩn bị dữ liệu; phân tích kết quả và viết bản nháp các file RESULTS.md; viết web demo LiveCheck; dựng slide, hình TikZ và kịch bản; tìm DOI qua Crossref; đóng vai người chấm | Mọi con số lấy từ log và JSON do kernel Kaggle sinh ra (thư mục `results/`), slide sinh số tự động từ JSON (`slides/make_numbers.py`); lỗi mã gốc được xác nhận bằng chạy thật từng bước; demo được kiểm trên Kaggle với mô hình thật; DOI kiểm qua Crossref; nhóm đọc lại toàn bộ và chịu trách nhiệm về nội dung |

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `patches/apply_compat.py` | Bản vá bốn chỗ, chạy lại không đổi gì |
| `data/make_synthetic_ocim.py` | Dữ liệu tổng hợp đúng định dạng LMDB của mã gốc |
| `data/prepare_ocim.py` | Chuyển video OCIM thật thành định dạng trên (MTCNN, phóng khung mặt 1,3 lần như phụ lục) |
| `data/DATA_REQUESTS.md` | Cách xin 5 bộ dữ liệu và mẫu thư cho giảng viên |
| `data/emails/` | Tin nhắn tiếng Việt cho giảng viên, TA; thư tiếng Anh đã điền sẵn cho từng bộ |
| `data/PUBLIC_ALTERNATIVES.md` | Bộ dữ liệu công khai chính thức và vì sao chọn NUAA |
| `data/prepare_nuaa.py` | Chuyển NUAA sang định dạng của mã gốc (mỗi ảnh là một "video" để chỉ số tính theo ảnh) |
| `data/synthaspoof.py`, `data/precompute_synthaspoof_boxes.py` | Bộ nạp không cần giải nén (`ZIP_STORED`) cho `SynthASpoof.zip`: tách `train/dev` theo ID không rò rỉ danh tính, cân bằng lớp theo loại tấn công, hỗ trợ cắt mặt MTCNN phóng `1,3x` chuẩn bài báo từ file tọa độ nén (~5 MB) |
| `baseline/erm_resnet18.py` | Mốc so sánh: ResNet-18 thường, cùng dữ liệu, cùng cài đặt, cùng cách chấm |
| `kaggle/nuaa_main.py` | Kernel nhánh dữ liệu mở: NUAA, FSL và ResNet-18; một hoặc nhiều seed (`--only-seed`, `--only-model`, `--mc-steps`) |
| `kaggle/crossdata_main.py` | Kernel thử khác bộ: nạp mọi checkpoint trong dataset, chấm trên mẫu Unidata và Axon |
| `kaggle/demo_check_main.py`, `kaggle/webui_check_main.py` | Kernel kiểm demo dòng lệnh và web demo với mô hình thật |
| `kaggle/build_kernel.py` | Đóng gói kernel Kaggle tự chứa (smoke hoặc chạy thật theo giao thức) |
| `kaggle/smoke_main.py` | Kernel smoke: mã gốc nguyên bản, mã đã vá, huấn luyện ngắn, test, đo chi phí |
| `kaggle/full_main.py` | Kernel chạy thật một giao thức (8000 bước), xuất `result_<P>.json` và checkpoint |
| `demo/infer.py` | Demo dòng lệnh thật/giả trên ảnh hoặc webcam |
| `demo/run_demo.py` | Khởi chạy LiveCheck một lệnh: kiểm gói, tự tải & kiểm SHA-256 checkpoint từ Release, warmup sẵn (`--check`, `--device`) |
| `demo/web/` | Web demo LiveCheck: `server.py` (FastAPI), `static/` (HTML, CSS, JS), `requirements.txt` |
| `eval/` | Bộ 5 chỉ số chấm thống nhất (`metrics.py`, `test_metrics.py`) và vẽ đường cong ROC/DET (`plots.py`): AUC, HTER@dev, TPR@FPR=5%/1%, ISO worst-case APCER/BPCER, chi phí & paired bootstrap |
| `report/` | Báo cáo Seminar 2 bằng LaTeX (cùng template Kaobook B4 với Seminar 1, chuẩn 4-6 trang nội dung) |
| `local/` | Mã chạy thử cục bộ trên SiW-Mv2 cho các biến thể khối toán tử Fourier (`make_variants.py`, `run_siw_types.py`, `eval_frames.py`, `filter_profile.py`) |
| `slides/` | Slide Seminar 2 (`seminar2_slides.tex`), kịch bản (`seminar2_script.tex`), `make_numbers.py` sinh `numbers.tex` từ kết quả |
| `results/smoke_20261111/` | Kết quả smoke tải về từ Kaggle: báo cáo JSON, log từng bước |
| `results/nuaa_ablation_20261118/` | Ablation bỏ loss tần số và K=4, 8 seed mỗi nhánh, đăng ký trước (`PREREG.md`, `RESULTS.md`) |
| `results/nuaa_seeds_20261113/` | **Kết quả NUAA chính thức**: 8 seed mỗi mô hình, nhánh K=4 (`RESULTS.md`, `summary.json`) |
| `results/crossdata_allseeds_20261113/` | **Thử khác bộ chính thức**: 6 seed mỗi mô hình, khoảng tin cậy bootstrap |
| `results/siw_cross_spoof_pilot_20261118/`, `siw_consensus_pilot_20261118/` | Kết quả pilot trên SiW-Mv2 cho đề xuất khối toán tử Fourier (V0-V9) và đối chứng đồng thuận dải tần |
| `results/nuaa_20261111/`, `nuaa_v2_20261112/`, `crossdata_20261112/`, `crossdata_v2_20261112/` | Các lần chạy trước, giữ lại để truy vết (lần 1 có baseline chưa công bằng) |
| `results/webcam_20261113/` | Thử webcam thật với mô hình FSL (chỉ điểm số, không ảnh) |

## Chạy

Nhánh dữ liệu mở NUAA (cần file cục bộ `seminar2/data/.nuaa_drive_id` chứa ID file Drive của bản
Detectedface lấy từ trang tải NUAA; file này gitignore vì điều khoản NUAA cấm chia sẻ link):

    python seminar2/kaggle/build_kernel.py seminar2/kaggle/stage_nuaa --nuaa --slug biometrics-s2-nuaa
    kaggle kernels push -p seminar2/kaggle/stage_nuaa

Lưu ý khi đọc kết quả: engine gốc chọn checkpoint tốt nhất bằng chính tập test (quy tắc AUC trừ HTER ở mỗi lần
đánh giá), nên nhóm báo cáo cả "tốt nhất theo quy tắc của mã" lẫn "bước cuối cùng".

Smoke (không cần dữ liệu thật):

    python seminar2/kaggle/build_kernel.py seminar2/kaggle/stage_smoke
    kaggle kernels push -p seminar2/kaggle/stage_smoke   # bật GPU T4 trong kernel-metadata.json

Chạy thật, sau khi có dữ liệu và đã tạo Kaggle dataset **riêng tư** `<owner>/<slug>`, mỗi giao thức một kernel:

    for P in M C I O; do
      python seminar2/kaggle/build_kernel.py seminar2/kaggle/stage_full_$P --protocol $P --data <owner>/<slug> \
        --slug biometrics-s2-full-$(echo $P | tr A-Z a-z) --seed 2022   # lặp lại với 2023, 2024
      kaggle kernels push -p seminar2/kaggle/stage_full_$P
    done

So sánh với Bảng 1 của bài báo (HTER, AUC %): M 5,95 / 98,52; C 7,33 / 97,86; I 5,45 / 98,77; O 10,88 / 96,29;
trung bình 7,40 / 97,86. Bài báo báo cáo một lần chạy; kế hoạch cho OCIM là ít nhất 3 seed mỗi giao thức để có độ lệch chuẩn.

Web demo (mở http://127.0.0.1:8000):

    pip install -r seminar2/demo/web/requirements.txt
    pip install --no-deps facenet-pytorch
    # Cách nhanh (tự tải & kiểm SHA-256 checkpoint v1_fsl_best_s2022.bin vào cache gitignore, warmup sẵn):
    python seminar2/demo/run_demo.py --check         # tự kiểm nhanh API rồi thoát
    python seminar2/demo/run_demo.py --device auto   # hoặc --device cpu
    # Hoặc gọi trực tiếp server:
    python seminar2/demo/web/server.py --repo docs/UniDefense --ckpt <path-to-.bin> --device auto

Demo dòng lệnh:

    python seminar2/demo/infer.py --repo docs/UniDefense --ckpt best_model_M.bin --webcam 0
