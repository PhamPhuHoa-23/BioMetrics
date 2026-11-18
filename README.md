# Sinh trắc học: Seminar 1 và Seminar 2, Nhóm 01 (HCMUS)

Chương sách: Chapter 20, *Spoof Detection Schemes* (Nixon, Aimale, Rowe), *Handbook of Biometrics*, Springer 2008.
Bài báo: J. Cao and C. Ma, "Towards generalized face anti-spoofing from a frequency shortcut view," WACV 2025.
Mã gốc của bài báo: https://github.com/VISION-SJTU/UniDefense (submodule `docs/UniDefense`, commit `6213c4e`).

Thành viên: Phạm Phú Hòa (23122030), Huỳnh Trung Kiệt (23122039), Đào Sỹ Duy Minh (23122041),
Trần Chí Nguyên (23122044), Nguyễn Lâm Phú Quý (23122048).

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `submission/` | **Bản nộp Seminar 1**: `Nhom01_..._Seminar1.pdf` |
| `template/` | Mã LaTeX của báo cáo Seminar 1 (kaobook), mỗi chương một file `tc*.tex` |
| `seminar2/` | **Seminar 2**: chạy lại bài báo, demo, kết quả. Đọc `seminar2/README.md` trước |
| `analysis/` | Phân tích phục vụ báo cáo: đo chi phí mô hình (`fsl_cost.py`); `toy_channel_dfm/` là thí nghiệm tổng hợp cũ, không còn dùng trong báo cáo |
| `docs/` | Đề bài (`seminar1.txt`), chương sách, bài báo, mã gốc (submodule), ảnh dùng trong báo cáo |
| `reports/`, `research_notes/` | Ghi chú nghiên cứu của nhóm |
| `STATE.md` | Tình trạng hiện tại, việc đang chạy, các bước tiếp theo |

## Build báo cáo Seminar 1

    cd template && pdflatex main && pdflatex main && pdflatex main

Ba lượt là để số trang mục lục ổn định. Trên TeX Live cần `babel` có `english` (đã cấu hình trong `main.tex`).

## Seminar 2 tóm tắt

- Mã gốc **không chạy được như phát hành** trên PyTorch hiện tại; `seminar2/patches/apply_compat.py` sửa 4 chỗ, có
  bằng chứng chạy trên Kaggle (`seminar2/results/smoke_20261111/`).
- Bốn bộ dữ liệu OCIM cần giảng viên ký thỏa thuận; thư soạn sẵn trong `seminar2/data/emails/`.
- Trong lúc chờ, nhánh dữ liệu mở NUAA đã chạy: FSL so với ResNet-18, 8 seed mỗi mô hình (`seminar2/results/nuaa_seeds_20261113/RESULTS.md`), và thử khác bộ trên 6 seed (`seminar2/results/crossdata_allseeds_20261113/RESULTS.md`).
- Demo: web LiveCheck (`seminar2/demo/web/`) và dòng lệnh (`seminar2/demo/infer.py`).

### Chạy web demo (LiveCheck)

Giao diện tự thiết kế (HTML, CSS, JavaScript) với backend FastAPI: tải ảnh hoặc kéo thả, webcam trực tiếp có khung mặt,
đồng hồ xác suất, thanh kéo ngưỡng, lịch sử, chế độ sáng và tối, dùng được trên điện thoại.

    git clone --recurse-submodules https://github.com/PhamPhuHoa-23/BioMetrics.git && cd BioMetrics
    python3 seminar2/patches/apply_compat.py docs/UniDefense
    pip install -r seminar2/demo/web/requirements.txt
    pip install --no-deps facenet-pytorch   # bộ dò mặt MTCNN; thiếu thì demo dùng Haar, bỏ sót mặt cắt sát
    gh release download checkpoints-nuaa-20261113 -R PhamPhuHoa-23/BioMetrics -p v1_fsl_best_s2022.bin -p SHA256SUMS.txt
    shasum -a 256 -c SHA256SUMS.txt --ignore-missing
    python seminar2/demo/web/server.py --repo docs/UniDefense --ckpt v1_fsl_best_s2022.bin
    # mở http://127.0.0.1:8000  (webcam chỉ chạy trên localhost hoặc HTTPS)

Xem giao diện không cần mô hình: `python3 -m http.server 8765 --directory seminar2/demo/web` rồi mở
`http://127.0.0.1:8765/static/index.html?mock=1` (kết quả ngẫu nhiên, chỉ để xem giao diện).

Checkpoint không nằm trong git mà ở GitHub Release `checkpoints-nuaa-20261113` (https://github.com/PhamPhuHoa-23/BioMetrics/releases/tag/checkpoints-nuaa-20261113): 31 file, kèm `SHA256SUMS.txt`.
Tải trên trình duyệt cũng được. `v1_fsl_best_s2022.bin` là checkpoint của demo.

## Dữ liệu và điều khoản

Không đưa bất kỳ dữ liệu sinh trắc nào vào repo. NUAA và CelebA-Spoof chỉ dùng cho nghiên cứu và cấm phát tán lại
(cả link tải của NUAA); OCIM và HQ-WMCA cần thỏa thuận do giảng viên ký. Chi tiết: `seminar2/data/PUBLIC_ALTERNATIVES.md`.
