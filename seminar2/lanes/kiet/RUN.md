# Lệnh đã chạy trong lane Kiệt

Chạy từ gốc repo, Python của Anaconda trên laptop (chỉ build và đẩy kernel; việc nặng chạy trên Kaggle). Tài khoản Kaggle lấy từ `~/.claude/skills/kaggle-research/kaggle_acc.py`; không có token nào trong repo. Mã Drive của NUAA nằm trong `seminar2/data/.nuaa_drive_id` (bị gitignore, theo điều khoản của NUAA không chia sẻ).

## K1. Test trên Kaggle CPU sạch
```bash
python seminar2/kaggle/synth/build.py --mode tests ...     # gói mọi tệp .py của seminar2 ở commit 6e023f5
# kernel hunhtrungkit/bm-fin-k1-tests v2, trong kernel:
pip install -r requirements.txt && pip install --no-deps facenet-pytorch
python -m pytest -p no:cacheprovider -v -rs <các tệp test>   # log: tests/pytest.log, tests/pytest_ablation_switches.log
```
Chạy lại cục bộ sau khi dời tệp vào lane (17/12): `python -m pytest -p no:cacheprovider seminar2 -q -rs` → 74 đạt.

## K2. Smoke 200 bước
```bash
python seminar2/kaggle/synth/ablation.py smoke --nuaa-id-file seminar2/data/.nuaa_drive_id   # boymagic/bm-fin-k2-smoke: nolf, notri, nodfm, nosim
python seminar2/kaggle/synth/pdtri.py smoke  --nuaa-id-file seminar2/data/.nuaa_drive_id     # boymagic/bm-fin-pdtri-smoke: full (đối chứng) + pdtri
python seminar2/kaggle/synth/poll_and_pull.py ...                                             # kéo log và results.json về ablation/smoke, bonus/pseudo_domain/smoke
```

## K3. Chưa chạy (chờ Hòa)
```bash
python seminar2/kaggle/synth/ablation.py launch --nuaa-id-file seminar2/data/.nuaa_drive_id --dry --stage D:/tmp/bm-k2-dry   # đã chạy: build 8 kernel, không đẩy
python seminar2/kaggle/synth/ablation.py boxes  --boxes-file D:/tmp/bm-fin-pull/boxes/synthaspoof_mtcnn_boxes.json.gz          # chưa chạy
python seminar2/kaggle/synth/ablation.py launch --nuaa-id-file seminar2/data/.nuaa_drive_id                                     # chưa chạy
```

## K4. Kiểm số
Đọc tay `seminar2/report/main.tex` từng dòng, đối chiếu tệp nguồn ghi trong `number_audit.md`; chi phí đo bằng `python analysis/model_cost.py` (ra `analysis/results/model_cost_20261217.json`).
