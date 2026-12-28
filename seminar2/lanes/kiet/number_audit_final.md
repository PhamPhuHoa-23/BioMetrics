# Kiểm số liệu: báo cáo Seminar 2 (2 số còn thiếu nguồn) và báo cáo đồ án cuối kỳ (issue #14)

Ngày kiểm: 22/12/2026, trên commit `c5ba16f`. Người kiểm: Kiệt (có Claude Code hỗ trợ, xem cuối file).

**Kết luận:** không số nào trong `final/report/` lệch với file nguồn. 78 số được tính lại bằng script và đều khớp. Khoảng 120 số còn lại (nguồn là bảng Markdown, PDF bài báo hoặc phép tính tay) được dò từng số và cũng khớp. Có 4 số chưa kiểm được từ bản clone sạch, vì file nguồn chỉ nằm trên máy Minh (mục 3). Hai số của Seminar 2 đã có nguồn (mục 1). Không sửa dòng nào trong báo cáo, theo đúng yêu cầu của issue.

Chạy lại phần tự động (chỉ cần thư viện chuẩn của Python):

    python seminar2/lanes/kiet/audit/check_numbers.py            # in bảng, mã thoát 1 nếu có số lệch
    python seminar2/lanes/kiet/audit/check_numbers.py --md seminar2/lanes/kiet/audit/auto_table.md

Script đã được thử ngược: sửa `\kthreeDfmUa` từ +0,97 thành +0,98 thì script báo `LỆCH` và trả mã 1.

## 1. Seminar 2: hai số chưa có nguồn (`seminar2/report/main.tex`)

| Số | Dòng | Nguồn tìm được | Đề nghị cho Hòa |
|---|---|---|---|
| O: 55 người, C: 50, I: 50, M: 35 | 154 | Bài gốc của từng bộ: OULU-NPU, Boulkenafet và cộng sự, FG 2017, tr. 612-618, DOI 10.1109/FG.2017.77 (55 người); CASIA-FASD, Zhang và cộng sự, ICB 2012, tr. 26-31, DOI 10.1109/ICB.2012.6199754 (50 người); Replay-Attack, Chingovska, Anjos, Marcel, BIOSIG 2012 (50 người; Crossref không có DOI); MSU-MFSD, Wen, Han, Jain, IEEE TIFS 10(4), 2015, tr. 746-761, DOI 10.1109/TIFS.2015.2400395 (35 người). DOI tra trên Crossref ngày 22/12. | Giữ số, thêm 4 trích dẫn này vào ô OCIM. Nếu không muốn thêm 4 mục vào tài liệu tham khảo thì bỏ phần số người trong ngoặc. |
| 16 GB VRAM | 181 | Bảng thông số NVIDIA T4: 16 GB GDDR6 (https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf). Kho không có file nào đo bộ nhớ GPU: `smoke_report.json` và `latency.json` chỉ ghi tên "Tesla T4". | Đổi câu thành "Tesla T4 (16 GB theo thông số của NVIDIA)" và thêm link, hoặc bỏ "16 GB VRAM". |

## 2. Báo cáo đồ án cuối kỳ (`final/report/`)

### 2.1 Kiểm tự động: 78/78 khớp

Bảng đầy đủ ở `audit/auto_table.md`. Phạm vi:

- E1, E2, E3 (Bảng `tab:synth`): AUC, HTER, APCER xấu nhất trong bộ; AUC trên Unidata/Axon và NUAA; hiệu ghép cặp với khoảng tin cậy. Nguồn `minh/e1`, `e2`, `e3` (`summary.json`, `hter.json`).
- K3, H3 (Bảng `tab:remove`): 8 hiệu số của K3, khoảng HTER 0,14 đến 0,27, số phép so (20), các số của H3. Nguồn `minh/k3`, `minh/h3`.
- Mức nhiễu giữa kernel 13,9 và 9,7 điểm (`minh/e2/replicate_gap.json`).
- Hiệu chỉnh sau đăng ký: hai macro và cả 32 ô của Bảng `tab:posthoc` (`minh/posthoc/before_after.json`).
- Độ trễ T4 (`minh/latency/latency.json`), độ trễ CPU, tham số và GFLOPs (`analysis/results/model_cost_20261217.json`), so khớp 1:N (`analysis/results/match_1toN_20261217.json`).
- Bộ xác thực khuôn mặt trên LFW: cả Bảng `tab:verify`, 72,6% và 2,6% của chuỗi đầy đủ (`minh/v1`, `v1b`, `v2`).
- Phụ thuộc lô của SIM ở H3, chương 2: 0,147, 0,002, 0,98 (`minh/h2q3_audit/audit/h2_q3.json`).

### 2.2 Dò tay: khớp

| Phần | Số | Nguồn |
|---|---|---|
| Bài báo (ch1, `numbers.tex` mục 1) | Bảng 1: 7,40, 97,86, SA-FAS 7,83, UDG-FAS 8,15 và 97,30, SSDG 7,38 và 15,61, HPDR 2,50 so với 5,95, 16 phương pháp. Bảng 2: 7,9 ± 10,2 và 11,7 ± 14,8. Bảng 3: 94,08 ± 4,60 và 92,43 ± 6,86. Bảng 4: 14,95, 93,36, 12,00, 94,74, 9,32, 96,34, mỗi bước giảm 1,9 đến 3,0 điểm. Bảng 5: 0,60 và 1,59. Hình 3: 30% đến 36%, 4% đến 26%, SSDG 10% đến 19% và 56% đến 87%, SA-FAS 5% và 66% | PDF trong `docs/`, đọc bằng `pdftotext` |
| Chi phí (ch1 Bảng chi phí) | 2,78/3,66; 0,59/0,53; 0,19/1,07; 0,07/0,04; 8,40/1,12; 11,83/5,35; 48 MB (12,02 triệu × 4 byte) | `analysis/README.md` dòng 19-25 |
| NUAA 8 seed (Bảng `tab:nuaa`, ch5) | cả 15 macro, trung vị K=4 15,17, số seed sụp 2/2/1, FSL tốt hơn ở 4/8 seed, độ lệch chuẩn 0,70 so với 14,36, tỷ số 1,01 (0,24; 5,65), 5,5% đến 10,2% | `seminar2/results/nuaa_seeds_20261113/RESULTS.md` |
| Ablation NUAA (Bảng `tab:remove`) | 8 macro `\abl*`, K=4 tốt hơn ở 6/8 seed | `seminar2/results/nuaa_ablation_20261118/RESULTS.md` |
| Khác bộ 6 seed (Bảng `tab:crossdata`) | 20 ô của bảng, 0,489 và 0,512 ở bước cuối, không seed nào vượt 0,61, tỷ lệ lọt 52%, 96%, 75%, 100% và 6% người thật bị chặn nhầm | `seminar2/results/crossdata_allseeds_20261113/RESULTS.md` |
| Hình `fig:roc-cd` | AUC gộp điểm 0,476 | `crossdata_allseeds_20261113/crossdata_results.json` |
| Ngưỡng 0,057 sang camera mới | 22,7% người thật bị chặn nhầm | `seminar2/results/crossdata_20261112/RESULTS.md` dòng 18 và 46 |
| E1 theo lát cắt (ch5) | APCER ảnh in 0,53, 5,98, 0,53; phát lại tối đa 0,56; 70% so với 45%; 0 trên 9 ảnh in A4 bị bắt | `seminar2/notes/error_analysis_e1.md` (sinh từ `minh/error_analysis/summary.json`) |
| Tỷ lệ ảnh in trong SynthASpoof | 3,7% (3.800 / 103.797) | tính lại |
| FTA SynthASpoof | 0,06% (9 / 15.561 ảnh thử) | tính lại từ số trong ch3 |
| C1 nén ảnh | 82%, gần 100% từ JPEG 75, 1,3% khi giảm độ phân giải, 45% | `minh/c1/RESULT.md` |
| Hiệu chỉnh sau đăng ký | +26,4 và +28,2 điểm AUC ma-nơ-canh, 63,6, AdaBN −4,2 | `minh/posthoc/RESULT.md` dòng 18, 19, 30 |
| H3 trên NUAA (ch2) | lệch 0,443, 2/100 quyết định đổi | `seminar2/lanes/quy/RESULT.md` dòng 47 |
| H2/H4 đường tắt tần số (ch2) | 8 so với 22 ô, ngưỡng AUC 0,90, 500 ảnh | `seminar2/lanes/hoa/freq_audit/RESULT.md` dòng 3, 14, 28 |
| Bảng `tab:compare` | 8 sai khác tương đối: −50,5%, +1,1%, +4,2%, +4,8%, −1,0%, −8,8%, +3,4%, −49,5% | tính lại |
| Bản gọn nhẹ | ít hơn 35% tham số (1 − 7,867/12,02 = 34,6%) | `model_cost_20261217.json` |
| Trùng người NUAA | 9/9 | `seminar2/results/nuaa_split_audit_20261220/` |

Số về dữ liệu, cấu hình và môi trường trong ch3 (103.797 ảnh, 12.614 ảnh NUAA, 70/15/15, phiên bản thư viện, 8.000 bước, 4 bản vá) giống bản Seminar 2 và đã khớp ở `number_audit.md` ngày 17/12.

## 3. Chưa kiểm được từ bản clone sạch

| Số | Lý do | Việc liên quan |
|---|---|---|
| `\synErmBpcerAtApcerFive`, `\synFslBpcerAtApcerFive`, `\synAblBpcerAtApcerFive`, `\synImpBpcerAtApcerFive` (cột BPCER@APCER 5% của Bảng `tab:synth`) | Tính từ `predictions.json.gz`, file này chỉ có trên máy Minh | Issue #17, mục 2. Khi file lên Release thì thêm 4 phép kiểm vào `check_numbers.py` |

## 4. Ghi chú, không phải số sai

1. `\costPrunedParams` = 11,83 (theo `analysis/README.md`: số tham số mà forward rút gọn dùng tới), còn `model_cost_20261217.json` ghi 12,02 cho `fsl_core_pruned` (đếm mọi tham số của module, kể cả khối giải mã không chạy). Hai số đo hai thứ khác nhau, và 12,02 − 0,19 = 11,83. Nếu vấn đáp hỏi thì trả lời theo cách này.
2. Bảng `tab:nuaa` ghi FSL K=4 với 3 seed (15,11 ± 6,69), còn Bảng `tab:remove` dùng 8 seed K=4 (13,93 ± 5,24). Cả hai đúng với nguồn của mình, nhưng người đọc có thể thấy hai số khác nhau. Có thể thêm một câu chú thích dưới Bảng `tab:nuaa`.
3. Hai macro `\latVerifierCpu` và `\synFslOffTestAuc` vẫn là `\pending` nhưng không chương nào dùng, nên không hiện "??" trong PDF.
4. Chữ đỏ "CẦN BỔ SUNG" còn ở `appendix.tex` (dòng 20, 27, 41) và `main.tex` dòng 113 (mã commit). Đây là việc của #12 và #13, không phải số liệu.
5. Ngưỡng demo 0,057 (`\demoThrTrain`) đúng với nguồn hiện tại, nhưng #17 sẽ tính lại. Nếu số đổi thì chạy lại script này.

## Khai báo AI

Claude Code (Anthropic) đọc file nguồn, viết `audit/check_numbers.py` và soạn bảng này. Kiệt cần tự chạy lại script và mở ngẫu nhiên vài dòng nguồn để đối chiếu trước khi đánh dấu xong.
