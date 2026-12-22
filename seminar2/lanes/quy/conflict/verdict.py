"""Apply the rules of PREREG.md to probe.json files.  python verdict.py FILE [FILE ...]"""
import json
import sys

import numpy as np

runs = {}
for path in sys.argv[1:]:                                      # one file per machine and model; no run may appear twice
    new = json.load(open(path))["runs"]
    assert not set(new) & set(runs), path
    runs.update(new)
if runs:
    for fam in sorted({k.rsplit("_s", 1)[0] for k in runs}):
        rs = [runs[k] for k in sorted(runs) if k.rsplit("_s", 1)[0] == fam]
        g0 = [r["auc"]["crit_S@S"] >= 0.95 and r["auc"]["crit_N@N"] >= 0.9 and r["null"]["conflicts"] <= 1 for r in rs]
        hit = {d: np.sum([r[d]["conflict"] for r in rs], 0) for d in ("S_to_N", "N_to_S")}
        rep = {d: [tuple(g) for g, n in zip(rs[0]["groups"], h) if n >= 2] for d, h in hit.items()}
        rho = [(r["rho"]["conflict"], r["rho"]["importance"]) for r in rs]
        g1 = any(rep.values())
        g2 = all(c > i for c, i in rho) and np.mean([c for c, _ in rho]) > 0
        out = {"family": fam, "seeds": len(rs), "G0 instrument valid": g0, "G1 conflict exists": g1, "groups in >= 2 seeds": rep,
               "G2 conflict beats importance": bool(g2), "rho (conflict, importance)": [(round(c, 2), round(i, 2)) for c, i in rho],
               "null conflicts": [r["null"]["conflicts"] for r in rs],
               "Unidata/Axon AUC": [round(r["auc"]["own@U"], 3) for r in rs], "NUAA test AUC": [round(r["auc"]["own@N"], 3) for r in rs],
               "one backward spearman": [[round(t["spearman"], 2) for t in r["one_backward"].values()] for r in rs]}
        if fam == "joint_fsl_official":
            out["DECISION"] = ("incomplete" if len(rs) < 3 else "instrument not valid, no conclusion" if not all(g0) else
                               "stop: no conflicting group" if not g1 else "stop: conflict does not beat importance" if not g2 else
                               "go to the training arms")
        print(json.dumps(out, indent=1, default=str))
