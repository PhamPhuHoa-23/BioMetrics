"""Check 1 of seminar2/notes/survey_format_bias.md: cross-domain HTER at the dev-EER threshold versus at the
target's own EER threshold (an oracle, reported only to show how much of the error is a shifted score scale).

Reads the same E1 predictions as error_analysis.py; writes target_threshold/summary.json.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
SEEDS = (2022, 2023, 2024)
MODELS = ("erm", "fsl_official")
SETS = ("crossdata_unidata_axon", "crossdata_nuaa")


def hter(y, s, t):
    apcer = float(np.mean(s[y == 1] < t))
    bpcer = float(np.mean(s[y == 0] >= t))
    return (apcer + bpcer) / 2, apcer, bpcer


def eer_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return float(thr[i])


def main() -> None:
    out: dict = {}
    for m in MODELS:
        for ds in SETS:
            rows = []
            for seed in SEEDS:
                d = HERE / "e1" / f"s{seed}" / f"{m}_s{seed}"
                p = json.loads(gzip.open(d / "predictions.json.gz").read())
                r = json.loads((d / "results.json").read_text(encoding="utf-8"))
                it = p[ds]
                y = np.array([0 if x["type"] == "live" else 1 for x in it])
                s = np.array([x["scores"]["final"] for x in it])
                t_dev = r["checkpoints"]["final"]["dev_eer_threshold"]
                t_tgt = eer_threshold(y, s)
                h_dev = hter(y, s, t_dev)
                h_tgt = hter(y, s, t_tgt)
                rows.append({"seed": seed, "thr_dev": t_dev, "thr_target_eer": t_tgt,
                             "hter_dev": h_dev[0], "apcer_dev": h_dev[1], "bpcer_dev": h_dev[2],
                             "hter_target": h_tgt[0], "apcer_target": h_tgt[1], "bpcer_target": h_tgt[2]})
            agg = {k: [float(np.mean([x[k] for x in rows])), float(np.std([x[k] for x in rows]))]
                   for k in ("hter_dev", "hter_target", "apcer_dev", "bpcer_dev")}
            out[f"{m}|{ds}"] = {"per_seed": rows, "mean_std": agg}
    (HERE / "target_threshold").mkdir(exist_ok=True)
    (HERE / "target_threshold" / "summary.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        a = v["mean_std"]
        print(f"{k:40s} HTER dev {a['hter_dev'][0]:.3f}±{a['hter_dev'][1]:.3f}  target-EER {a['hter_target'][0]:.3f}±{a['hter_target'][1]:.3f}"
              f"  (APCER {a['apcer_dev'][0]:.3f} BPCER {a['bpcer_dev'][0]:.3f} at dev thr)")


if __name__ == "__main__":
    main()
