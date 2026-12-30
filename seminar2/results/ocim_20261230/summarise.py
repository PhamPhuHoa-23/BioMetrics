"""Tính AUC, HTER theo video từ scores.npz. Chạy: python summarise.py  (cần numpy, scipy)

Điểm của video là trung bình điểm các khung hình. Ngưỡng là điểm EER trên tập kiểm định của ba bộ nguồn, không dùng bộ đích.
HTER* dùng ngưỡng EER ngay trên bộ đích như mã của tác giả, chỉ để đối chiếu với bài báo.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
TARGETS = {"oulu": "OULU-NPU", "casia": "CASIA-FASD", "nuaa": "NUAA", "msu": "MSU-MFSD"}
SEEDS = (2022, 2023, 2025)
z = np.load(HERE / "scores.npz")
vids, first, inv = np.unique(z["video"], return_index=True, return_inverse=True)
cnt = np.bincount(inv)
live, src, val = z["label"][first] == 1, z["source"][first], z["is_val"][first]
METHODS = list(dict.fromkeys(k.split("|")[0] for k in z.files if "|" in k))


def auc(y, s):
    """AUC; s có thể là ma trận (mỗi hàng một mô hình)."""
    n1 = y.sum()
    n0 = len(y) - n1
    return (rankdata(s, axis=-1)[..., y].sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def eer_threshold(y, s):
    th = np.unique(s)
    far = np.array([(s[~y] >= t).mean() for t in th])
    frr = np.array([(s[y] < t).mean() for t in th])
    return th[np.argmin(abs(far - frr))]


def hter(y, s, t):
    return ((s[~y] >= t).mean() + (s[y] < t).mean()) / 2


V = {(m, t, s): np.bincount(inv, z[f"{m}|{t}|{s}"]) / cnt for m in METHODS for t in TARGETS for s in SEEDS}
rows = []
for (m, t, s), v in V.items():
    te, va = src == t, val & (src != t)
    thr = eer_threshold(live[va], v[va])
    rows.append({"method": m, "target": t, "seed": s, "auc": auc(live[te], v[te]), "hter": hter(live[te], v[te], thr),
                 "hter_target_thr": hter(live[te], v[te], eer_threshold(live[te], v[te])), "val_auc": auc(live[va], v[va])})
with open(HERE / "per_run.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows({k: round(float(x), 6) if isinstance(x, (float, np.floating)) else x for k, x in r.items()} for r in rows)

# Khoảng tin cậy 95%: lấy mẫu lại video trong từng bộ đích và từng lớp, 1.000 lần, cùng một mẫu cho mọi phương pháp.
rng = np.random.RandomState(0)
boot = np.zeros((1000, len(METHODS)))
for t in TARGETS:
    p, q = np.where((src == t) & live)[0], np.where((src == t) & ~live)[0]
    A = np.stack([V[m, t, s] for m in METHODS for s in SEEDS])
    y = np.r_[np.ones(len(p), bool), np.zeros(len(q), bool)]
    for b in range(1000):
        i = np.r_[rng.choice(p, len(p)), rng.choice(q, len(q))]
        boot[b] += auc(y, A[:, i]).reshape(len(METHODS), -1).mean(1) / len(TARGETS)


def cell(m, t, k):
    x = np.array([r[k] for r in rows if r["method"] == m and r["target"] == t]) * 100
    return x.mean(), x.std(ddof=1)


def avg(m, k):   # trung bình bốn bộ của từng seed, rồi trung bình và độ lệch chuẩn qua ba seed
    x = np.array([np.mean([r[k] for r in rows if r["method"] == m and r["seed"] == s]) for s in SEEDS]) * 100
    return x.mean(), x.std(ddof=1)


num = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")
pm = lambda c: f"{num(c[0])} ± {num(c[1])}"
summary = {}
for j, m in enumerate(METHODS):
    d = (boot[:, METHODS.index("FSL")] - boot[:, j]) * 100
    summary[m] = {"auc": avg(m, "auc"), "hter": avg(m, "hter"), "hter_target_thr": avg(m, "hter_target_thr"),
                  "auc_ci95": list(np.quantile(boot[:, j], [.025, .975]) * 100),
                  "fsl_minus": avg("FSL", "auc")[0] - avg(m, "auc")[0], "fsl_minus_ci95": list(np.quantile(d, [.025, .975]))}
json.dump(summary, open(HERE / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)


def table(ms, head, line):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(line(m)) + " |" for m in ms])


order = sorted((m for m in METHODS if m != "FSL tắt DFM"), key=lambda m: -summary[m]["auc"][0])
T = list(TARGETS)
ci = lambda c: f"[{num(c[0])}; {num(c[1])}]"
print("AUC\n" + table(order, ["Phương pháp"] + [TARGETS[t] for t in T] + ["Trung bình", "KTC 95%"], lambda m: [m] + [pm(cell(m, t, "auc")) for t in T] + [pm(summary[m]["auc"]), ci(summary[m]["auc_ci95"])]))
print("\nHTER\n" + table(order, ["Phương pháp"] + [TARGETS[t] for t in T] + ["Trung bình", "HTER*"], lambda m: [m] + [pm(cell(m, t, "hter")) for t in T] + [pm(summary[m]["hter"]), pm(summary[m]["hter_target_thr"])]))
print("\nFSL trừ\n" + table([m for m in order if m != "FSL"], ["So với", "Chênh lệch AUC", "KTC 95%"], lambda m: [m, num(summary[m]["fsl_minus"]), ci(summary[m]["fsl_minus_ci95"])]))
print("\nDFM\n" + table(["ResNet-18", "FSL tắt DFM", "FSL"], ["Mô hình"] + [TARGETS[t] for t in T] + ["AUC trung bình", "HTER trung bình", "FSL trừ (KTC 95%)"], lambda m: [m] + [pm(cell(m, t, "auc")) for t in T] + [pm(summary[m]["auc"]), pm(summary[m]["hter"]), "" if m == "FSL" else f'{num(summary[m]["fsl_minus"])} {ci(summary[m]["fsl_minus_ci95"])}']))
