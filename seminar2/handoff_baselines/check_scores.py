"""Kiểm tra file điểm của một phương pháp trước khi gửi:  python check_scores.py <thư mục chứa TEN_target_sSEED.npz> --faces ext.npz,ext2.npz"""
import argparse, glob, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--faces", required=True); a = ap.parse_args()
n = sum(len(np.load(f, allow_pickle=True)["label"]) for f in a.faces.split(","))
files = sorted(glob.glob(os.path.join(a.dir, "*_s*.npz"))); bad = 0
for f in files:
    z = np.load(f)["score"]
    ok = z.shape == (n,) and np.isfinite(z).all() and z.std() > 0
    bad += not ok; print("OK  " if ok else "BAD ", os.path.basename(f), z.shape, "mean %.3f std %.3f" % (z.mean(), z.std()))
print(len(files), "file,", bad, "lỗi; cần", n, "điểm mỗi file (cao = thật)")
