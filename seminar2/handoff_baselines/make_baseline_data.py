"""Chia dữ liệu cho một phương pháp baseline theo đúng protocol leave-one-dataset-out của bài báo.

  python make_baseline_data.py --faces ext.npz,ext2.npz --target msu --out data_msu.npz

Đầu ra (một file cho mỗi miền đích):
  train_x  uint8 [N,256,256,3] RGB, mặt đã cắt (biên 1.3x)       train_y  1 = thật, 0 = giả
  train_domain  0..2 (miền nguồn, dùng cho các phương pháp cần nhãn miền)  train_video  tên video
  val_x / val_y / val_domain     15% video giữ lại của 3 miền nguồn  -> CHỌN NGƯỠNG VÀ CHECKPOINT Ở ĐÂY, không dùng miền đích
  domain_names   tên 3 miền nguồn theo thứ tự train_domain
  all_order_note  điểm số phải xuất cho TOÀN BỘ mặt theo thứ tự nối ext.npz rồi ext2.npz (xem README)
Quy tắc giữ lại: crc32(tên video) % 1000 < 150 (giống multi_source.is_val). Miền đích KHÔNG nằm trong file.
"""
import argparse, zlib
import numpy as np

SOURCES = ("msu", "casia", "oulu", "nuaa")   # OCIM-4: M, C, O và NUAA thay Replay-Attack (I)
ap = argparse.ArgumentParser()
ap.add_argument("--faces", required=True); ap.add_argument("--target", required=True, choices=SOURCES)
ap.add_argument("--out", required=True); ap.add_argument("--val-frac", type=float, default=0.15)
a = ap.parse_args()
parts = [np.load(f, allow_pickle=True) for f in a.faces.split(",")]
cat = lambda k: np.concatenate([p[k] for p in parts])
x, video, label, source = cat("x"), cat("video").astype(str), cat("label"), cat("source").astype(str)
isval = np.array([zlib.crc32(v.encode()) % 1000 < int(a.val_frac * 1000) for v in video])
srcs = [s for s in SOURCES if s != a.target]
out = {"domain_names": np.array(srcs)}
for part, sel in (("train", ~isval), ("val", isval)):
    idx = np.where(sel & np.isin(source, srcs))[0]
    out[f"{part}_x"] = x[idx]; out[f"{part}_y"] = label[idx].astype(np.int64)
    out[f"{part}_domain"] = np.array([srcs.index(s) for s in source[idx]]); out[f"{part}_video"] = video[idx]
np.savez(a.out, **out)
print(a.target, {k: v.shape for k, v in out.items() if k.endswith("_x")}, "live ratio train", out["train_y"].mean().round(3))
