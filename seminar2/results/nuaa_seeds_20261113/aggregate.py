"""Merge NUAA v2 (seeds 2022-2024) with the 2026-11-13 CPU campaign (seeds 2025-2029, FSL with K=4).

  python3 seminar2/results/nuaa_seeds_20261113/aggregate.py

Arms: fsl (released config, K=3), erm (ResNet-18, same optimizer), fslk4 (K=4 as in the supplementary).
Stability = spread of the final-step HTER across seeds, reported as the FSL/ResNet-18 SD ratio with a bootstrap
CI. The two models share a seed number but not their sampling stream, so the per-seed differences are descriptive.
"""
import json
import random
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
DIRS = [HERE.parent / "nuaa_v2_20261112", HERE]
runs = {"fsl": {}, "erm": {}, "fslk4": {}}
for d in DIRS:
    for f in sorted(d.glob("biometrics-s2-nuaa-cpu-*/*.json")):
        j = json.loads(f.read_text())
        if f.name.startswith("erm_s"):
            if j.get("evals"):
                runs["erm"][j["seed"]] = j["evals"]
        elif f.name == "nuaa_results.json":
            arm = "fslk4" if j.get("mc_steps") == 4 else "fsl"
            for r in j.get("fsl", []):
                if r.get("evals") and r.get("rc", 0) == 0:
                    runs[arm][r["seed"]] = r["evals"]


def dedup(ev):
    d = {e["step"]: e for e in ev}
    return [d[k] for k in sorted(d)]


def msd(xs):
    return [round(st.mean(xs), 2), round(st.stdev(xs), 2) if len(xs) > 1 else None]


out = {"note": "HTER/AUC in %, per-image on the official NUAA test list; code rule = eval with max(AUC-HTER) on the "
               "test set; final = step 3000; +- is the sample SD", "arms": {}}
final = {}
for arm, by_seed in runs.items():
    if not by_seed:
        continue
    seeds = sorted(by_seed)
    ev = [dedup(by_seed[s]) for s in seeds]
    best = [max(e, key=lambda x: x["auc"] - x["hter"]) for e in ev]
    fin = [e[-1] for e in ev]
    final[arm] = {s: 100 * f["hter"] for s, f in zip(seeds, fin)}
    out["arms"][arm] = {
        "seeds": seeds, "n": len(seeds),
        "best_hter": msd([100 * b["hter"] for b in best]), "best_auc": msd([100 * b["auc"] for b in best]),
        "final_hter": msd([100 * f["hter"] for f in fin]), "final_auc": msd([100 * f["auc"] for f in fin]),
        "final_hter_median": round(st.median(100 * f["hter"] for f in fin), 2),
        "final_hter_range": [round(min(100 * f["hter"] for f in fin), 2), round(max(100 * f["hter"] for f in fin), 2)],
        "final_hter_over_20pct": sum(100 * f["hter"] > 20 for f in fin),
        "per_seed": {s: {"best_step": b["step"], "best_hter": round(100 * b["hter"], 2),
                         "final_hter": round(100 * f["hter"], 2), "final_auc": round(100 * f["auc"], 2)}
                     for s, b, f in zip(seeds, best, fin)},
    }

if "fsl" in final and "erm" in final:
    common = sorted(set(final["fsl"]) & set(final["erm"]))
    diff = [final["fsl"][s] - final["erm"][s] for s in common]
    rng = random.Random(0)
    a = [final["fsl"][s] for s in final["fsl"]]
    b = [final["erm"][s] for s in final["erm"]]
    ratios = []
    for _ in range(4000):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        sa, sb = st.stdev(ra), st.stdev(rb)
        if sb > 0:
            ratios.append(sa / sb)
    ratios.sort()
    out["fsl_vs_erm_final"] = {
        "paired_seeds": common,
        "fsl_minus_erm_mean": round(st.mean(diff), 2),
        "fsl_better_seeds": sum(x < 0 for x in diff),
        "sd_ratio_fsl_over_erm": round(st.stdev(a) / st.stdev(b), 3),
        "sd_ratio_ci95": [round(ratios[int(0.025 * len(ratios))], 3), round(ratios[int(0.975 * len(ratios)) - 1], 3)],
    }
if "fsl" in final and "fslk4" in final:
    common = sorted(set(final["fsl"]) & set(final["fslk4"]))
    out["k4_vs_k3_final"] = {"paired_seeds": common,
                             "k4_minus_k3": {s: round(final["fslk4"][s] - final["fsl"][s], 2) for s in common}}
(HERE / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=1))
for arm, v in out["arms"].items():
    print(arm, v["n"], "best", v["best_hter"], "final", v["final_hter"], "median", v["final_hter_median"],
          "range", v["final_hter_range"], ">20%:", v["final_hter_over_20pct"])
