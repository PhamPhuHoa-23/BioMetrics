"""Apply PREREG.md to probe.json.  python verdict.py results/probe.json"""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

R = json.load(open(sys.argv[1]))
runs = R["runs"]
fsl = [r for r in runs if r.startswith("fsl_official")]
g = lambda r, op, k="synth_live_flagged": runs[r][op][k]
mean = lambda op, k="synth_live_flagged", rs=fsl: float(np.mean([g(r, op, k) for r in rs]))
live = np.array([it["type"] == "live" for it in R["items"]])
ratio = np.array(R["item_ratio"])
rho = {r: float(spearmanr(ratio[live], np.array(g(r, "clean", "item_margin"))[live])[0]) for r in runs}
o = {"n_runs": len(runs)}
o["anchors"] = {"clean_max": max(g(r, "clean") for r in runs), "ycc_max": max(g(r, "ycc") for r in runs),
                "jpeg75_min": min(g(r, "jpeg75") for r in runs), "auc_min": min(g(r, "clean", "synth_auc") for r in runs)}
a = o["anchors"]
o["anchors_pass"] = a["clean_max"] <= 0.02 and a["ycc_max"] <= 0.02 and a["jpeg75_min"] >= 0.90 and a["auc_min"] >= 0.99
ch, lu, bo = mean("chroma_half"), mean("luma_half"), mean("both_half")
o["M1"] = ("supported" if ch >= 0.5 and min(g(r, "chroma_half") for r in fsl) >= 0.3 and max(lu, bo) <= 0.10
           else "refuted" if ch < 0.10 else "inconclusive")
o["M2"] = all(g(r, "jpeg75_chroma") >= 2 * g(r, "jpeg75_luma") and g(r, "jpeg75_chroma") > 0 for r in fsl)
v = list(rho.values())
o["M3"] = "supported" if sum(x <= -0.3 for x in v) >= 5 else "refuted" if sum(x > -0.1 for x in v) >= 5 else "inconclusive"
o["M3_spearman"] = rho
drop = mean("clean", "real_live_flagged") - mean("luma_half", "real_live_flagged")
gain = mean("luma_half", "real_auc") - mean("clean", "real_auc")
o["M4"], o["M4_drop"], o["M4_auc_gain"] = bool(drop >= 0.20 and gain >= 0.05), drop, gain
o["H_noise"], o["H_tone"] = mean("noise") >= 0.5, mean("tone_real") >= 0.5
o["gate"] = bool(o["anchors_pass"] and o["M1"] == "supported" and (o["M3"] == "supported" or o["M4"]))
o["table"] = {op: {m: {k: round(mean(op, k, [r for r in runs if r.startswith(m)]), 3) for k in
                       ("synth_live_flagged", "synth_spoof_missed", "real_live_flagged", "real_attack_missed", "real_auc", "nuaa_live_flagged")}
                   for m in ("fsl_official", "erm")} for op in runs[fsl[0]]}
o["per_seed_flagged"] = {op: {r: round(g(r, op), 3) for r in runs} for op in runs[fsl[0]]}
print(json.dumps(o, indent=1))
