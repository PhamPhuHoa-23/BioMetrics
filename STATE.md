# BioMetrics: Seminar 1 (Sinh trắc học, HCMUS)

## Now (2026-11-10)
Báo cáo Seminar 1 hoàn chỉnh: `template/main.tex` (kaobook, khổ B4), nội dung chính đúng 10 trang (giới hạn 8 đến 10).
File nộp: `submission/NhomXX_..._Seminar1.pdf`. Đề bài: `docs/seminar1.txt`.

## Build
    cd template && pdflatex main && pdflatex main && pdflatex main   # 3 lượt: bản build sạch cần lượt thứ 3 để số trang mục lục ổn định
Trên TeX Live/TinyTeX cần `\usepackage[english,vietnamese]{babel}` và không nạp `kaotheorems` (đã sửa).

## Manual steps for the user
1. Điền số nhóm: thay `XX` trong `template/main.tex` (3 chỗ), build lại, đổi tên file nộp.
2. Cả nhóm đọc lại chương 5 (TC5) và phụ lục B (khai báo AI); bổ sung công cụ AI khác nếu thành viên nào đã dùng.
3. Trưởng nhóm nộp lên Moodle, mục Seminar 1.

## Decisions ledger
- 2026-11-10: giữ khổ B4 (không đổi A4); đóng góp chia đều 20%; số nhóm để XX cho nhóm tự điền.
- 2026-11-10: chấm giả lập theo rubric 2 vòng: 7,4 lên khoảng 8,6 trước các sửa vòng 2. Đã sửa: cầu nối Li 2004 (chương 20 tr. 413 và bài báo cùng trích), công thức điểm số MSI, hạn chế lấy từ phụ lục bài báo, TC5 có giả thuyết, cách đo, baseline, rủi ro; tham khảo theo thứ tự IEEE.

## Còn mở (chỉ nhóm làm được)
- Bảng phân công: ghi cụ thể ai phụ trách chương nào (vấn đáp hỏi theo phần mình phụ trách).
- Hình quy trình MSI trong core-technique.tex đang tắt (\iffalse) vì bật lên sẽ quá 10 trang.
- 2026-11-10: vòng 3 chấm giả lập khoảng 9,35/10; sau đó đọc mã UniDefense (commit 6213c4e, model/fsl.py): bộ giải mã chạy khi suy luận; cấu hình OCIM đặt K=3 (phụ lục ghi 4); DFM áp dụng với xác suất 0,5 mỗi lô; không có trọng số đã huấn luyện. Đã đưa vào TC2, TC4, TC5. Bảng phân công ghi theo chương (Minh chọn).

## Việc cho Seminar 2
- Mã nguồn: docs/UniDefense (submodule). Cấu hình mô hình: config_template/ocim/model_fsl.yml, engine OCIM. Cần dữ liệu OCIM (phải xin giấy phép) và trọng số ResNet18 ImageNet.
- 2026-11-10: vòng 4 chấm giả lập khoảng 9,45/10. TC3 thêm tương đồng đặc trưng theo dải tần (wavelet theo mức của MSI và dải tần của DFM); TC5 thêm Heusch 2020 và Bảng 5.1 minh họa cơ chế trên dữ liệu tổng hợp (analysis/toy_channel_dfm, 10 seed, chạy lại cho kết quả trùng từng byte). Sửa nốt 4 lỗi vòng 4. Trần còn lại: chạy thật trên HQ-WMCA thuộc Seminar 2.

## Manual steps trước khi nộp (cập nhật)
1. Điền số nhóm (3 chỗ XX trong template/main.tex), build lại, đổi tên file nộp.
2. Mỗi bạn đọc phần mình được ghi trong Bảng A.1; ai phụ trách chương 5 chạy lại `python3 analysis/toy_channel_dfm/toy_dfm.py` (phụ lục B ghi nhóm đã chạy lại).
3. Ai dùng công cụ AI khác thì bổ sung vào phụ lục B.
- 2026-11-10: hai người chấm mới, độc lập. Vòng 1: TA 9,5, giảng viên 9,3. Vòng 2: TA 9,9, giảng viên 9,6. Đã sửa lỗi vòng 2 và chạy khảo sát độ nhạy cho thí nghiệm tổng hợp (sweep.py, 9 cấu hình, quy luật giữ ở 9/9).
- 2026-11-10: vòng chấm cuối: TA 10,0/10, giảng viên 9,75/10 ("đủ tốt để nộp"). Bản chốt. Trang 10 đã kín: sửa thêm chữ ở chương 4 hoặc 5 sẽ tràn sang 11 trang, nếu cần thì cắt "Đề xuất phụ" trước.
- 2026-11-10 (Kiệt): ghép phần còn thiếu từ nhánh `kiet/seminar1-polish` vào main, phụ lục B giữ nguyên văn. Gồm: bỏ `kaorefs` (hết 2 lỗi `\openbox`, `\thmname`); cột "Nơi công bố" ở Bảng 2.1; Bảng 3.1 rộng bằng khổ chữ; TC1 khai triển điểm số thành siêu phẳng + ghi chú lề "Vì sao tám đặc trưng"; TC4 thêm ISO/IEC 30107-3 và độ phủ của DFM trong mã (8 vòng l1=1..8, 142/256 vị trí, 113 vị trí tần số cao không bao giờ bị che); TC5 thêm số đo chi phí (12,0 M tham số, 6,42 GFLOPs; bỏ khối giải mã 2-3 còn 5,35 GFLOPs, logit không đổi; `analysis/fsl_cost.py`) và đề xuất phủ vòng l1=9..16. Bố cục: khoảng trống đầu chương 1,2 cm xuống 0,4 cm, thu nhỏ 3 hình; nội dung vẫn 10 trang.
- 2026-11-10: kiểm chứng cuối: build sạch từ git archive không lỗi (cần 3 lượt pdflatex); 17 trích dẫn khớp 17 tài liệu; 66 số liệu dò lại với chương sách, Rowe 2008, bài báo, phụ lục và mã nguồn đều khớp; thí nghiệm chạy lại trùng từng byte. Sửa "[35]" thành "tài liệu số 35" để không lẫn với trích dẫn của báo cáo.
- 2026-11-10 (Minh, sau khi gộp bản của Kiệt): kiểm lại các bổ sung của Kiệt: khai triển siêu phẳng đúng đại số; lập luận Fisher hạng 1 đúng; 142/256 vị trí và 113 vị trí l1>8 khớp generate_disc; bảng chi phí trong analysis/README.md nhất quán (12,02 M; 6,42 và 5,35 GFLOPs; 17%). Chưa chạy lại fsl_cost.py trên Mac (quy định không chạy model trên Mac). Bản gộp build 3 lượt sạch, nội dung vẫn 10 trang.
- 2026-11-10: TA chấm lại bản gộp phần của Kiệt: vẫn 10/10. Còn chờ Kiệt: nếu phần Kiệt thêm (fsl_cost.py, ISO 30107-3, độ phủ mặt nạ) có dùng AI thì ghi vào phụ lục B.
- 2026-11-10: Minh xác nhận Kiệt có dùng AI (Claude Code, như commit 873fd88 của Kiệt ghi). Đã thêm mục (8) vào phụ lục B cho phần Kiệt bổ sung.
- 2026-11-10: điền Nhóm 01 (bìa, metadata PDF); file nộp đổi tên thành submission/Nhom01_23122030_23122039_23122041_23122044_23122048_Seminar1.pdf. Bước tay còn lại: trưởng nhóm nộp file này lên Moodle, mục Seminar 1.
- 2026-11-10: TA mới chấm file nộp 9,35 và tìm ra chú thích Hình 1.7 bị Hình 1.8 đè (do hình bị thu nhỏ). Đã sửa: chú thích đặt cạnh hình, nhãn hình/bảng thống nhất dạng 'Hình 1.8.', chú thích ngắn cho Bảng 5.1 trong danh sách bảng, bỏ đường dẫn analysis/ khỏi bài, bảng phân công ghi phần chương 4-5 của Kiệt. Vẫn 10 trang.
- 2026-11-10: TA chấm lại file nộp: khoảng 9,45/10, 'nộp được'. Căn trái bảng phụ lục B. Bản nộp cuối.

## Seminar 2 (bắt đầu 2026-11-11)
- Gói ở `seminar2/` (README là nguồn chính). Smoke trên Kaggle T4 (hnhhctiliu/biometrics-s2-smoke, 3 lần đẩy): quy trình chạy hết với bản vá; mã gốc nguyên bản hỏng ở `.next()`, chỉ sửa lỗi môi trường thì hỏng ở engine (TypeError sum_real) -> lỗi định tuyến engine được xác nhận bằng chạy thật. 0,71 s/bước, ước 1,6 h một giao thức.
- Đo chi phí của Kiệt chạy lại độc lập trên Kaggle: 6,42 và 5,35 GFLOPs, logit trùng.
- HTER của mã gốc chọn ngưỡng EER trên chính tập test miền đích (lạc quan); ghi trong README.
- Chặn bởi dữ liệu: cả 5 bộ cần giảng viên biên chế ký giấy phép, gửi từ email trường (seminar2/data/DATA_REQUESTS.md).
- Bước tay cho nhóm: nhờ giảng viên ký và gửi 4 đơn OCIM (OULU-NPU, CASIA-FASD, Replay-Attack, MSU-MFSD); khi có dữ liệu chạy prepare_ocim.py, tạo Kaggle dataset riêng tư, rồi chạy vòng lặp trong README.
- 2026-11-11 chiều: soạn thư xin dữ liệu từng bộ (`seminar2/data/emails/`); tra dữ liệu công khai chính thức: chỉ NUAA và CelebA-Spoof mở (`PUBLIC_ALTERNATIVES.md`). Chạy nhánh dữ liệu mở NUAA trên Kaggle (hnhhctiliu/biometrics-s2-nuaa): FSL so với ResNet-18 ERM, 3 seed, 3000 bước. ID Drive của NUAA chỉ nằm ở `seminar2/data/.nuaa_drive_id` (gitignore, điều khoản cấm chia sẻ link). Engine gốc gộp điểm theo video và chọn checkpoint trên tập test; đã xử lý/ghi rõ.
- 2026-11-11 tối: NUAA xong (hnhhctiliu/biometrics-s2-nuaa, 1,46 h T4). FSL so với ResNet-18, 3 seed: theo quy tắc chọn của mã (nhìn tập test) HTER 7,06±2,07 so với 12,84±3,44; bước cuối 18,09±4,33 so với 17,59±4,58 (độ lệch chuẩn mẫu) (ngang nhau); trung bình 12 lần đánh giá 14,26 so với 19,22. Kết quả ở seminar2/results/nuaa_20261111/RESULTS.md. Checkpoint .bin không vào git. CelebA-Spoof trên Kaggle chỉ có bản cá nhân đăng lại (vi phạm điều khoản không phát tán) nên không dùng.
- 2026-11-11 khuya: viết kernel kiểm demo (`seminar2/kaggle/demo_check_main.py`, build bằng `build_kernel.py --demo-check hnhhctiliu/biometrics-s2-nuaa --owner hnhhctiliu`): chọn ngưỡng EER trên tập TRAIN NUAA, báo HTER test ở ngưỡng cố định đó (con số không nhìn tập test), chạy CLI demo, lưu demo_grid.jpg. Chưa chạy: hnhhctiliu bận 2 phiên GPU, các tài khoản khác hết quota tới 2026-11-12 02:07 UTC. Một vòng lặp nền thử đẩy lại mỗi 10 phút (có thể đã dừng cùng phiên).
## Next steps (Seminar 2)
1. Đẩy kernel demo-check (lệnh trên, rồi `kaggle_pool.py push seminar2/kaggle/stage_democheck --prefer hnhhctiliu ...`, phải là hnhhctiliu vì checkpoint riêng tư), tải `demo_check.json`, `demo_grid.jpg` về `seminar2/results/`.
2. Nhóm gửi tin nhắn TA/giảng viên (`seminar2/data/emails/00_...`) để xin OCIM; có dữ liệu thì chạy 4 giao thức × 3 seed theo README.
3. Tuỳ chọn: thư LivDet (`emails/06_`) cho thí nghiệm phụ vân tay theo từng vật liệu.
- 2026-11-12: agent rà lỗi gói Seminar 2; đã sửa: LMDB lock=False (mount chỉ đọc), glob dataset theo cả hai kiểu mount, seed fixed_randomness(42) của engine (FSL 3 seed trước đây chỉ khác khởi tạo), bộ tối ưu ERM khớp FSL (amsgrad, không weight decay tham số 1 chiều), regex nhận nan, prepare_ocim đếm video và assert hai lớp, demo_check dùng >=. RESULTS.md bỏ câu "FSL nhìn chung tốt hơn", thêm bảng theo seed. Kiểm demo chạy CPU trên daosyduyminh (checkpoint ở dataset riêng tư daosyduyminh/biometrics-s2-fsl-nuaa-ckpt). Cả pool hết quota GPU tới 2026-11-14.
- Next: 14/11 chạy lại NUAA (build_kernel --nuaa) với seed và optimizer đã sửa.
- 2026-11-12: kiểm demo xong (CPU): AUC test 97,34%; ngưỡng EER trên train 0,057 cho HTER test 7,97% (APCER 15,9%, BPCER 0); ngưỡng 0,5 cho 13,29%. CLI demo đúng (thật 0,000, giả 0,996). Ảnh demo_grid.jpg không vào git (điều khoản NUAA). Kernel NUAA v2 (seed + optimizer đã sửa) build sẵn ở seminar2/kaggle/stage_nuaa_v2, chờ quota GPU 14/11: `python3 ~/PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py push seminar2/kaggle/stage_nuaa_v2 --accelerator NvidiaTeslaT4 --exclude tntduong,nvviet05,nguyendinhhaduong` (owner trong metadata là daosyduyminh; pool sẽ ghi lại owner).
- 2026-11-12: web demo Gradio (`seminar2/demo/app.py`), kiểm trên Kaggle CPU (daosyduyminh/biometrics-s2-webapp-check) qua gradio_client: 20/20 ảnh test NUAA đúng ở ngưỡng 0,057, xác suất app trùng gọi trực tiếp (sai khác 0,0); bước dò mặt Haar bỏ sót 3/6 ảnh NUAA đã cắt sát (app báo hướng dẫn đúng). README gốc repo đã viết.
- 2026-11-12: thay Gradio bằng web demo tự thiết kế LiveCheck (`seminar2/demo/web/`: FastAPI + HTML/CSS/JS). Kiểm trên Kaggle CPU (daosyduyminh/biometrics-s2-webui-check): trang 200, 20/20 ảnh test đúng, API trùng gọi trực tiếp, 70-110 ms/ảnh; Playwright chụp UI thật (SPOOF 0,999 / LIVE 0,000). Ảnh chụp có mặt NUAA nên không vào git. Xem UI không cần model: `?mock=1`.
- 2026-11-12: đặt tác vụ tự động `biometrics-nuaa-v2-rerun` chạy 08:00 ngày 14/11 (giờ VN): build lại và đẩy kernel NUAA v2, chờ xong, tải kết quả, viết RESULTS.md v2, cập nhật README/STATE, commit và push. Cần app Claude đang mở lúc đó (nếu tắt, chạy khi mở lại).
- 2026-11-12: tìm thêm dữ liệu mở: mẫu do chủ sở hữu đăng trên Kaggle (Unidata, Axon Labs; CC BY-NC(-ND)) và SynthASpoof (form, CC BY-NC-SA; `seminar2/data/emails/07_SynthASpoof.md`). Chạy kiểm tra khác bộ dữ liệu (daosyduyminh/biometrics-s2-crossdata, CPU): AUC gộp 0,494; in A4 0,901; cắt rời 0,689; phát lại 0,615; ma-nơ-canh 0,077 (lọt 100%); BPCER 22,7% ở ngưỡng 0,057. Kết quả ở seminar2/results/crossdata_20261112/RESULTS.md.
- Next tuỳ chọn: xin SynthASpoof (sinh viên tự điền form) để huấn luyện trên dữ liệu tổng hợp rồi thử khác bộ.
- 2026-11-12: slide Seminar 2 xong: `seminar2/slides/seminar2_slides.pdf` (Beamer metropolis, 17 trang, không overlay) và kịch bản `seminar2_script.pdf` (3 trang). Build: `cd seminar2/slides && python3 make_numbers.py && pdflatex seminar2_slides && pdflatex seminar2_slides` (tương tự cho script). Sau khi NUAA v2 chạy xong 14/11, chạy lại make_numbers.py nếu đổi nguồn số.
- 2026-11-12: slide nâng cấp: 30 trang, vẽ TikZ (cảnh tấn công, phổ Fourier và MSI, đường tắt, kiến trúc FSL, tái tạo, DFM theo vòng tần số đúng mã, SIM, APCER/BPCER, luồng dữ liệu, kiến trúc demo, nối chương 20), biểu đồ điểm từng mẫu từ crossdata JSON (`slides/data/`), 21 tài liệu tham khảo kiểu IEEE (DOI kiểm qua Crossref), trích dẫn trên từng slide. Kịch bản viết lại theo 25 slide.
- 2026-11-12: slide dựng lại theo github.com/NLPQuy/make-slides (clone tham khảo ở `_ref/make-slides`, gitignore): slidekit.sty + checkslides.sh chép vào seminar2/slides; lualatex, Fira Sans, mỗi frame một takeaway + một bằng chứng, nguồn ở dòng xám; trang mục có dàn bài; 0 lệnh thu nhỏ chữ, 0 tràn. Trong sandbox cần `TEXMFVAR=$TMPDIR/texmf-var TEXMFCACHE=$TMPDIR/texmf-var`. Kịch bản viết lại theo 33 slide.
- 2026-11-12: chấm giả lập Seminar 2 (2 agent, rubric tự suy vì đề chưa có): giảng viên 7,0/10, TA 7,25/10. Đã sửa: README thêm phân công (bản đề xuất, nhóm xác nhận) + khai báo AI + hướng dẫn chạy lại cho người ngoài, 4 bản vá (không phải ba), K=4 chưa chạy, giới hạn dò mặt Haar 3/6; RESULTS NUAA dùng độ lệch chuẩn mẫu; crossdata nêu nhiễu camera và loại tấn công; slide: MSSV, DOI, link mã gốc ở bìa, slide phân công và AI, sửa 5-15% (không phải 4-26%), 'xu hướng không phải quy luật', demo dùng Haar không phải MTCNN, 'trong thử nghiệm này'.
- Còn lại từ chấm giả lập: gọn deck còn khoảng 24 slide (bỏ trang mục, gộp 3 slide tái lập), phóng chữ dòng nguồn và sơ đồ, sửa bộ đếm trang x/27, script thêm mốc phút + kịch bản demo + 5 câu vấn đáp, bootstrap CI cho AUC cross-data, ghi chương 20 chỉ cảnh báo ý ROC gộp (ý 1 là câu hỏi mở), repo đang private nên link 404, LICENSE.
- 2026-11-12 (tiếp): làm nốt góp ý chấm giả lập: bootstrap CI cho AUC khác bộ (`results/crossdata_20261112/bootstrap_ci.json`, macro `\cd*Ci`); deck gọn còn 25 slide (bỏ 5 trang mục, gộp 3 slide tái lập, 'Ba kết quả chính' lên slide 2), chân trang x/25 khớp; dòng nguồn phóng từ footnotesize lên small (slidekit.sty); chương 20 ghi đúng: một câu hỏi mở + một cảnh báo; script có mốc phút, người trình bày từng phần, bước demo, 6 câu vấn đáp. Còn lại cho nhóm: xác nhận bảng phân công, mở public repo (link 404), LICENSE tùy nhóm; NUAA v2 tự chạy 14/11.
- 2026-11-12: chấm lại sau sửa: 8,4/10. Trần ~9,3-9,5 cần OCIM + NUAA v2. Nhóm tự làm: chốt tỷ lệ đóng góp (bỏ chữ 'đề xuất'), mở public repo, kiểm webcam thật.

## Running jobs (2026-11-12 ~06:40 UTC)
- 2026-11-12 14:10 UTC: 4/6 kernel NUAA v2 xong (ResNet-18 cả 3 seed, FSL seed 2024), kết quả và `aggregate.py` ở `seminar2/results/nuaa_v2_20261112/` (commit aed1729). ResNet-18 sau khi sửa bộ tối ưu: HTER theo quy tắc của mã 8,87 ± 1,80%, bước cuối 19,76 ± 14,36% (seed 2024 dao động mạnh). FSL seed 2024: 6,18% / bước cuối 12,98%. FSL seed 2022, 2023 còn chạy (CPU, khoảng 7,5 giờ mỗi lần, hạn 12 giờ là 18:40 UTC). Log 'Spat 0, Freq 0' chỉ là lỗi hiển thị của mã gốc (khóa real_freq_loss so với real_lf_loss), loss tần số vẫn được huấn luyện (lambda_lf 1,0).
- NUAA v2 trên Kaggle **CPU** (không tốn quota GPU; engine gốc chạy CPU bằng 5 chỗ sửa chỉ trong kernel: bỏ SyncBN, cuda->cpu, nccl->gloo): trngbotrn/biometrics-s2-nuaa-cpu-fsl-2022, kakagotto/...-fsl-2023, minh2duy/...-fsl-2024, trngthtnhi/...-erm-2022, tonngohan/...-erm-2023, chunaiu/...-erm-2024. Seed 2022 lưu checkpoint best + final cho cả FSL và ResNet-18. Lấy kết quả: `kaggle_pool.py output <kernel> <dir>`. Nếu xong trước 14/11 thì hủy tác vụ hẹn giờ biometrics-nuaa-v2-rerun.
- XONG 06:46 UTC: webui-check-v2, MTCNN dò 6/6 ảnh cắt sát (Haar 3/6), 20/20, API trùng trực tiếp (`seminar2/results/webui_check_20261112_mtcnn/`).
- Sau khi NUAA v2 xong: tạo dataset riêng tư chứa 4 checkpoint seed 2022, chạy `build_kernel.py --crossdata --cpu --ckpt-dataset <đó>` (crossdata_main giờ chấm FSL và ResNet-18, bản chọn theo mã và bản bước cuối).
- 2026-11-12 08:05 UTC: sửa slide Dữ liệu và kịch bản: NUAA dùng mặt cắt sẵn (Detectedface), MTCNN chỉ cho mẫu mới và OCIM. Vòng theo dõi nền kiểm 6 kernel NUAA v2 CPU mỗi 10 phút (tối đa 10 giờ); xong thì tải kết quả, viết RESULTS v2, chạy crossdata 4 checkpoint, hủy tác vụ hẹn giờ 14/11.
