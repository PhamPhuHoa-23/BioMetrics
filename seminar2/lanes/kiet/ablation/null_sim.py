"""Null-hypothesis false-positive rate of three K3 decision rules, 3 seeds per arm.
Run: python seminar2/lanes/kiet/ablation/null_sim.py <repo root> 200 300   (about 9 min on a laptop CPU; output in null_sim_result.txt)
Same resampling scheme as seminar2.eval.metrics.paired_cluster_bootstrap_ci (seeds with
replacement, shared across arms; images with replacement), AUC via average ranks
(0.5 tie credit, equal to roc_auc_exact). Checked against the shared function first."""
import sys, numpy as np
from scipy.stats import rankdata
sys.path.insert(0, sys.argv[1])
from seminar2.eval.metrics import paired_cluster_bootstrap_ci, roc_auc_exact
T = 4.303
def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def boot_ci(y, A, B, n_boot, rng):
    d = []
    for _ in range(n_boot):
        si = rng.integers(0, 3, 3); ii = rng.integers(0, len(y), len(y)); yb = y[ii]
        d.append(np.mean([auc(yb, A[k][ii]) for k in si]) - np.mean([auc(yb, B[k][ii]) for k in si]))
    return np.quantile(d, [0.025, 0.975])
rng = np.random.default_rng(11)
# 1) agreement check with the shared implementations
y = np.r_[np.zeros(40, int), np.ones(35, int)]
s = rng.normal(0, 1, 75) + 0.5 * y
assert abs(auc(y, s) - roc_auc_exact(y, s)) < 1e-12
ss = np.round(s, 1); assert abs(auc(y, ss) - roc_auc_exact(y, ss)) < 1e-12
A = [y * 0.4 + rng.normal(0, 1, 75) for _ in range(3)]; B = [y * 0.3 + rng.normal(0, 1, 75) for _ in range(3)]
ref = paired_cluster_bootstrap_ci(y, A, B, n_boot=2000, seed=0)["ci95_diff"]
mine = boot_ci(y, A, B, 2000, np.random.default_rng(0))
print("check CI shared", np.round(ref, 3), "fast", np.round(mine, 3))
n_sim, n_boot = int(sys.argv[2]), int(sys.argv[3])
for name, nl, ns in [("Unidata-like 75/62", 75, 62), ("NUAA-like 3362/5761", 3362, 5761)]:
    y = np.r_[np.zeros(nl, int), np.ones(ns, int)]
    fb = ft = fboth = 0; sds = []
    for _ in range(n_sim):
        run = lambda: y * rng.normal(0.6, 0.15) + rng.normal(0, 1, len(y))
        A = [run() for _ in range(3)]; B = [run() for _ in range(3)]
        a = np.array([auc(y, x) for x in A]); b = np.array([auc(y, x) for x in B]); d = a - b
        sds.append(a.std(ddof=1))
        lo, hi = boot_ci(y, A, B, n_boot, rng)
        h = T * d.std(ddof=1) / np.sqrt(3); tl, th = d.mean() - h, d.mean() + h
        bx, tx = lo > 0 or hi < 0, tl > 0 or th < 0
        fb += bx; ft += tx; fboth += (lo > 0 and tl > 0) or (hi < 0 and th < 0)
    print(f"{name}: seed AUC SD~{np.mean(sds):.3f}; false positive: bootstrap {fb/n_sim:.2f}, t {ft/n_sim:.2f}, both {fboth/n_sim:.2f} ({n_sim} sims, {n_boot} draws)", flush=True)
