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
| `analysis/` | Phân tích phục vụ báo cáo: đo chi phí mô hình (`fsl_cost.py`), thí nghiệm tổng hợp ở TC5 |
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
- Trong lúc chờ, nhánh dữ liệu mở NUAA đã chạy: FSL so với ResNet-18, 3 seed (`seminar2/results/nuaa_20261111/RESULTS.md`).
- Demo: dòng lệnh (`seminar2/demo/infer.py`) và web (`seminar2/demo/app.py`, Gradio).

### Chạy web demo

    git submodule update --init
    pip install -r seminar2/demo/requirements_demo.txt
    python seminar2/demo/app.py --repo docs/UniDefense --ckpt <fsl_nuaa_best_s2022.bin>
    # mở http://127.0.0.1:7860 ; thêm --share để có link công khai tạm thời

Checkpoint (48 MB) không nằm trong git; lấy từ dataset Kaggle riêng tư `daosyduyminh/biometrics-s2-fsl-nuaa-ckpt`
hoặc output của kernel `hnhhctiliu/biometrics-s2-nuaa`.

## Dữ liệu và điều khoản

Không đưa bất kỳ dữ liệu sinh trắc nào vào repo. NUAA và CelebA-Spoof chỉ dùng cho nghiên cứu và cấm phát tán lại
(cả link tải của NUAA); OCIM và HQ-WMCA cần thỏa thuận do giảng viên ký. Chi tiết: `seminar2/data/PUBLIC_ALTERNATIVES.md`.
