"""Collect the six NUAA v2 kernel outputs into summary.json.

  python3 seminar2/results/nuaa_v2_20261112/aggregate.py
"""
import json
import statistics as st
from pathlib import Path

D = Path(__file__).parent
runs = {"fsl": {}, "erm": {}}
for f in sorted(D.glob("biometrics-s2-nuaa-cpu-*/*.json")):
    d = json.loads(f.read_text())
    if f.name.startswith("erm_s"):
        runs["erm"][d["seed"]] = d["evals"]
    elif f.name == "nuaa_results.json":
        for r in d.get("fsl", []):
            if r.get("evals"):
                runs["fsl"][r["seed"]] = r["evals"]


def dedup(ev):
    d = {e["step"]: e for e in ev}
    return [d[k] for k in sorted(d)]


def msd(xs):
    return [round(st.mean(xs), 2), round(st.stdev(xs), 2) if len(xs) > 1 else None]


out = {"note": "per-image metrics on the official NUAA test list; code rule = eval with max(AUC-HTER) on the test set; "
               "final = step 3000; +- is the sample SD (n-1)", "models": {}}
for model, by_seed in runs.items():
    seeds = sorted(by_seed)
    ev = [dedup(by_seed[s]) for s in seeds]
    best = [max(e, key=lambda x: x["auc"] - x["hter"]) for e in ev]
    fin = [e[-1] for e in ev]
    out["models"][model] = {
        "seeds": seeds,
        "per_seed": {s: {"best": {k: b[k] for k in ("step", "hter", "auc")},
                         "final": {k: f[k] for k in ("step", "hter", "auc")},
                         "mean_hter_all_evals": round(100 * st.mean(x["hter"] for x in e), 2)}
                     for s, b, f, e in zip(seeds, best, fin, ev)},
        "best_hter": msd([100 * b["hter"] for b in best]),
        "best_auc": msd([100 * b["auc"] for b in best]),
        "final_hter": msd([100 * f["hter"] for f in fin]),
        "final_auc": msd([100 * f["auc"] for f in fin]),
        "all_evals_hter": round(100 * st.mean(x["hter"] for e in ev for x in e), 2),
    }
(D / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
