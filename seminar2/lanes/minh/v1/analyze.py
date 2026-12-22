"""Apply PREREG.md to scores.json: python3 analyze.py [scores.json] > prints and writes summary.json"""
import json, sys
from pathlib import Path
import numpy as np


def cp(k, n, a=0.05):
    from scipy.stats import beta
    return (0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k)))


def threshold_at_far(imp, far):
    """Smallest accept threshold (score >= t) whose FMR on `imp` is at most `far`."""
    s = np.sort(imp)[::-1]
    return float(np.nextafter(s[int(np.floor(far * len(s)))], np.inf))


def analyse(d):
    rows = d["rows"]; thr = d["threshold"]
    ok = [r for r in rows if r["s"] is not None]
    y = np.array([r["y"] for r in ok]); s = np.array([r["s"] for r in ok]); f = np.array([r["fold"] for r in ok])
    g, i = s[y == 1], s[y == 0]
    fm, fn = int((i >= thr).sum()), int((g < thr).sum())
    order = np.unique(s); fmr = np.array([(i >= t).mean() for t in order]); fnmr = np.array([(g < t).mean() for t in order])
    k = int(np.argmin(np.abs(fmr - fnmr)))
    ng, ni = sum(r["y"] == 1 for r in rows), sum(r["y"] == 0 for r in rows)
    out = dict(n_genuine=ng, n_impostor=ni, n_genuine_scored=len(g), n_impostor_scored=len(i), n_images=d["n_images"], fta_images=len(d["fta"]),
               threshold=thr, fmr=fm / len(i), fmr_ci=cp(fm, len(i)), fnmr=fn / len(g), fnmr_ci=cp(fn, len(g)),
               far_incl_fta=fm / ni, frr_incl_fta=(fn + ng - len(g)) / ng,
               eer=float((fmr[k] + fnmr[k]) / 2), eer_threshold=float(order[k]),
               auc=float(np.mean([(np.sum(i < x) + 0.5 * np.sum(i == x)) / len(i) for x in g])), cv={})
    for far in (0.01, 0.001):
        tar, act, th = [], [], []
        for q in range(10):
            t = threshold_at_far(s[(y == 0) & (f != q)], far); th.append(t)
            tar.append(float((s[(y == 1) & (f == q)] >= t).mean())); act.append(float((s[(y == 0) & (f == q)] >= t).mean()))
        out["cv"][str(far)] = dict(tar_mean=float(np.mean(tar)), tar_sd=float(np.std(tar, ddof=1)), realised_far=float(np.mean(act)), threshold_mean=float(np.mean(th)))
    return out


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("scores.json"))
    out = analyse(json.loads(src.read_text()))
    src.with_name("summary.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
