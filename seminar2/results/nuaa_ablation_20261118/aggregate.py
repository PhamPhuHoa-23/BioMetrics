"""Paired comparisons registered in PREREG.md: fslnolf (lambda_lf 0) and fslk4 (K=4) against the released FSL, 8 seeds.

  python3 seminar2/results/nuaa_ablation_20261118/aggregate.py
"""
import json
import random
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
DIRS = [HERE.parent / "nuaa_v2_20261112", HERE.parent / "nuaa_seeds_20261113", HERE]
runs = {"fsl": {}, "fslk4": {}, "fslnolf": {}}
for d in DIRS:
    for f in sorted(d.glob("biometrics-s2-nuaa-cpu-*/nuaa_results.json")):
        j = json.loads(f.read_text())
        arm = "fslnolf" if j.get("lambda_lf") == 0 else "fslk4" if j.get("mc_steps") == 4 else "fsl"
        for r in j.get("fsl", []):
            if r.get("evals") and r.get("rc", 0) == 0:
                runs[arm][r["seed"]] = r["evals"]


def dedup(ev):
    d = {e["step"]: e for e in ev}
    return [d[k] for k in sorted(d)]


def summary(evals):
    ev = dedup(evals)
    best = max(ev, key=lambda x: x["auc"] - x["hter"])
    return {"final_hter": 100 * ev[-1]["hter"], "best_hter": 100 * best["hter"], "final_auc": 100 * ev[-1]["auc"]}


def paired(a, b, key):
    seeds = sorted(set(a) & set(b))
    diff = [a[s][key] - b[s][key] for s in seeds]
    if len(diff) < 2:
        return {"seeds": seeds, "n": len(diff)}
    rng = random.Random(0)
    boots = sorted(st.mean(rng.choice(diff) for _ in diff) for _ in range(4000))
    lo, hi = boots[int(0.025 * 4000)], boots[int(0.975 * 4000) - 1]
    verdict = "worse_than_fsl" if lo > 0 else "better_than_fsl" if hi < 0 else "no_detectable_effect"
    return {"seeds": seeds, "n": len(diff), "mean_diff": round(st.mean(diff), 2), "ci95": [round(lo, 2), round(hi, 2)],
            "per_seed": {s: round(x, 2) for s, x in zip(seeds, diff)}, "verdict": verdict}


S = {arm: {s: summary(ev) for s, ev in by.items()} for arm, by in runs.items()}
out = {"note": "HTER in %, positive diff = arm worse than released FSL; 95% bootstrap over seeds (4000, seed 0)",
       "arms": {arm: {"seeds": sorted(v), "n": len(v),
                      "final_hter": [round(st.mean(x["final_hter"] for x in v.values()), 2),
                                     round(st.stdev(x["final_hter"] for x in v.values()), 2) if len(v) > 1 else None],
                      "best_hter": [round(st.mean(x["best_hter"] for x in v.values()), 2),
                                    round(st.stdev(x["best_hter"] for x in v.values()), 2) if len(v) > 1 else None],
                      "final_over_20pct": sum(x["final_hter"] > 20 for x in v.values()),
                      "per_seed": {s: {k: round(x, 2) for k, x in r.items()} for s, r in sorted(v.items())}}
                for arm, v in S.items() if v}}
for arm in ("fslnolf", "fslk4"):
    if S[arm]:
        out[f"A_{arm}_minus_fsl"] = {k: paired(S[arm], S["fsl"], k) for k in ("final_hter", "best_hter")}
(HERE / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=1))
for arm, v in out["arms"].items():
    print(arm, v["n"], "final", v["final_hter"], "best", v["best_hter"], ">20%:", v["final_over_20pct"])
