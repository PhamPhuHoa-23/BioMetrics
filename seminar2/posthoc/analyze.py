"""Aggregate the post-hoc kernels (PREREG: seminar2/results/posthoc_20261217/PREREG.md).

  python analyze.py RESULT_DIR [--boot 2000]
RESULT_DIR holds ph_meta.json and ph_<checkpoint>.json files (pulled kernel outputs, any sub-folder). Writes
RESULT_DIR/posthoc_summary.json: per-seed metrics of every arm and the pre-registered paired differences with
bootstrap CIs over seeds and target items.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import core as C  # noqa: E402
from seminar2.eval.metrics import select_dev_threshold  # noqa: E402

KS = (5, 10)
FAV = {"auc": +1, "auc_mannequin": +1, "worst_apcer": -1, "bpcer": -1, "acer": -1}
for t in C.ATTACK_TYPES:
    FAV[f"auc_{t}"] = +1


# ------------------------------------------------------------------ loading
def load(result_dir):
    metas = [json.load(open(f)) for f in sorted(glob.glob(f"{result_dir}/**/ph_meta.json", recursive=True))]
    if not metas:
        raise SystemExit("no ph_meta.json found")
    items = metas[0]["items"]
    for m in metas[1:]:
        if m["items"] != items or m["draws"] != metas[0]["draws"]:
            raise SystemExit("kernels disagree on the target item list or the draws")
    ckpts = {}
    for f in sorted(glob.glob(f"{result_dir}/**/ph_*_nuaa_*.json", recursive=True)):
        d = json.load(open(f)); ckpts[d["name"]] = d
    return metas[0], ckpts


def eer_thr(y, s):
    return select_dev_threshold(y, s, criterion="eer")["threshold"]


# ------------------------------------------------------------------ arms of one checkpoint
def build_arms(meta, d):
    """Return {arm: (scores, threshold, eval_mask)}; draw arms are lists over draws."""
    items = meta["items"]
    n = len(items)
    lab = np.array([0 if it["type"] == "live" else 1 for it in items])
    full = np.ones(n, bool)
    s = np.asarray(d["plain"]["s"], float)
    ref_y, ref_s, ref_u = np.asarray(d["ref"]["y"]), np.asarray(d["ref"]["s"], float), np.asarray(d["ref"]["logd2"], float)
    tau_ref = eer_thr(ref_y, ref_s)
    ref_c, c, u = C.logit(ref_s), C.logit(s), np.asarray(d["plain"]["logd2"], float)
    ref_f, fused = C.zfuse(ref_c, ref_u, ref_c, ref_u), C.zfuse(c, u, ref_c, ref_u)
    ref_rk, rk = C.rank_fuse(ref_c, ref_u, ref_c, ref_u), C.rank_fuse(c, u, ref_c, ref_u)
    arms = {"plain": (s, tau_ref, full),
            "adabn_all": (np.asarray(d["adabn_all"]["s"], float), tau_ref, full),
            "fused": (fused, eer_thr(ref_y, ref_f), full),
            "maha": (u, eer_thr(ref_y, ref_u), full),
            "rankfuse": (rk, eer_thr(ref_y, ref_rk), full)}
    draws = meta["draws"]
    for k in KS:
        pl, a1, a2 = [], [], []
        for r, dr in enumerate(draws[str(k)]):
            enr, mask = np.asarray(dr["enroll"]), np.asarray(dr["eval_mask"], bool)
            ad = d[f"adabn_k{k}"][r]
            if list(ad["enroll"]) != list(enr):
                raise ValueError("draw mismatch between meta and checkpoint")
            scored = np.array([v is not None for v in ad["s"]])
            if (scored != mask).any() or scored[enr].any() or mask[enr].any():
                raise ValueError("leakage: an enrolled item is scored or the evaluation set differs")
            s2 = np.array([np.nan if v is None else v for v in ad["s"]], float)
            pl.append((s, tau_ref, mask))
            a1.append((s, C.enrollment_threshold(s[enr]), mask))
            a2.append((s2, C.enrollment_threshold(ad["enroll_s"]), mask))
        arms[f"plain_d{k}"], arms[f"a1_k{k}"], arms[f"a2_k{k}"] = pl, a1, a2
    return arms, lab, tau_ref


def metrics_one(lab, types, s, thr, w):
    """All metrics of one arm for item weights w (0 = not in the evaluation set)."""
    att, live = lab == 1, lab == 0
    sa, sl, wa, wl = s[att], s[live], w[att], w[live]
    G = (sa[:, None] > sl[None, :]) + 0.5 * (sa[:, None] == sl[None, :])
    g = G @ wl
    out = {"auc": float(wa @ g / (wa.sum() * wl.sum()))}
    ta = types[att]
    for t in C.ATTACK_TYPES:
        m = ta == t
        out[f"auc_{t}"] = float(wa[m] @ g[m] / (wa[m].sum() * wl.sum()))
    out["auc_mannequin"] = out["auc_mask_3d_mannequin"]
    ap = [float(wa[ta == t] @ (sa[ta == t] < thr) / wa[ta == t].sum()) for t in C.ATTACK_TYPES]
    for t, v in zip(C.ATTACK_TYPES, ap):
        out[f"apcer_{t}"] = v
    out["worst_apcer"] = max(ap)
    out["bpcer"] = float(wl @ (sl >= thr) / wl.sum())
    out["acer"] = 0.5 * (out["worst_apcer"] + out["bpcer"])
    return out


def arm_metrics(arm, lab, types, w):
    if isinstance(arm, list):  # mean over draws
        ms = [metrics_one(lab, types, np.where(mask, s, 0.0), thr, w * mask) for s, thr, mask in arm]
        return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    s, thr, mask = arm
    return metrics_one(lab, types, s, thr, w * mask)


COMPARISONS = [  # (name, method arm, baseline arm, metrics, primary metric or None)
    ("a1_k5", "a1_k5", "plain_d5", ["acer", "worst_apcer", "bpcer"], "acer"),
    ("a1_k10", "a1_k10", "plain_d10", ["acer", "worst_apcer", "bpcer"], "acer"),
    ("a2_k5", "a2_k5", "plain_d5", ["auc", "auc_mannequin", "worst_apcer", "bpcer", "acer"], "auc"),
    ("a2_k10", "a2_k10", "plain_d10", ["auc", "auc_mannequin", "worst_apcer", "bpcer", "acer"], "auc"),
    ("fused", "fused", "plain", ["auc_mannequin", "auc", "worst_apcer", "bpcer", "acer"], "auc_mannequin"),
    ("a2_k5_vs_a1", "a2_k5", "a1_k5", ["worst_apcer", "bpcer", "acer"], None),
    ("a2_k10_vs_a1", "a2_k10", "a1_k10", ["worst_apcer", "bpcer", "acer"], None),
    ("adabn_all", "adabn_all", "plain", ["auc", "auc_mannequin", "worst_apcer", "bpcer", "acer"], None),
    ("maha", "maha", "plain", ["auc_mannequin", "auc", "worst_apcer", "bpcer", "acer"], None),
    ("rankfuse", "rankfuse", "plain", ["auc_mannequin", "auc", "worst_apcer", "bpcer", "acer"], None),
]
ARMS = sorted({c[1] for c in COMPARISONS} | {c[2] for c in COMPARISONS})


def per_seed_deltas(arms_by_seed, lab, types, w):
    """{comparison: {metric: array over seeds}} and the per-seed arm metrics."""
    am = [{a: arm_metrics(arms[a], lab, types, w) for a in ARMS} for arms in arms_by_seed]
    dl = {c: {m: np.array([x[meth][m] - x[base][m] for x in am]) for m in ms} for c, meth, base, ms, _ in COMPARISONS}
    return dl, am


def verdict(lo, hi, fav):
    if lo > 0 or hi < 0:
        return "improvement" if (lo > 0) == (fav > 0) else "worse"
    return "no detectable difference"


def analyze(meta, ckpts, n_boot=2000, seed=0):
    items = meta["items"]
    lab = np.array([0 if it["type"] == "live" else 1 for it in items])
    types = np.array([it["type"] for it in items])
    strata = [np.flatnonzero(types == t) for t in ["live", *C.ATTACK_TYPES]]
    out = {"n_items": len(items), "n_live": int((lab == 0).sum()), "families": {}}
    rng = np.random.default_rng(seed)
    fams = sorted({d["family"] for d in ckpts.values()})
    prepared = {}
    for fam in fams:
        names = sorted(n for n, d in ckpts.items() if d["family"] == fam)
        built = [build_arms(meta, ckpts[n]) for n in names]
        prepared[fam] = (names, [x[0] for x in built], [x[2] for x in built])
    boots = {fam: [] for fam in fams}
    ones = np.ones(len(items))
    for b in range(n_boot):
        w = np.zeros(len(items))
        for st in strata:
            np.add.at(w, rng.choice(st, size=len(st), replace=True), 1.0)
        for fam in fams:
            names, arms_by_seed, _ = prepared[fam]
            si = rng.integers(0, len(names), len(names))
            dl, _ = per_seed_deltas(arms_by_seed, lab, types, w)
            boots[fam].append({c: {m: float(v[si].mean()) for m, v in mm.items()} for c, mm in dl.items()})
    for fam in fams:
        names, arms_by_seed, taus = prepared[fam]
        dl, am = per_seed_deltas(arms_by_seed, lab, types, ones)
        res = {"checkpoints": names, "tau_ref": dict(zip(names, taus)),
               "per_seed": {n: a for n, a in zip(names, am)}, "deltas": {}}
        for c, meth, base, ms, prim in COMPARISONS:
            res["deltas"][c] = {}
            for m in ms:
                bs = np.array([bt[c][m] for bt in boots[fam]])
                lo, hi = (np.percentile(bs, [2.5, 97.5]).tolist() if n_boot else (float("nan"), float("nan")))
                v = dl[c][m]
                res["deltas"][c][m] = {"est": float(v.mean()), "lo": lo, "hi": hi, "per_seed": v.tolist(),
                                       "n_seeds_favourable": int((np.sign(v) == FAV[m]).sum()),
                                       "primary": m == prim,
                                       "verdict": verdict(lo, hi, FAV[m]) if n_boot else None}
        out["families"][fam] = res
    out["n_boot"] = n_boot
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    meta, ckpts = load(a.result_dir)
    print("checkpoints:", sorted(ckpts))
    res = analyze(meta, ckpts, a.boot)
    json.dump(res, open(os.path.join(a.result_dir, "posthoc_summary.json"), "w"), indent=1)
    for fam, r in res["families"].items():
        for c, mm in r["deltas"].items():
            for m, v in mm.items():
                print(f"{fam:4s} {c:14s} {m:14s} {v['est']:+.3f} ({v['lo']:+.3f}; {v['hi']:+.3f}) "
                      f"{v['n_seeds_favourable']}/{len(r['checkpoints'])} {'*' if v['primary'] else ' '} {v['verdict']}")
