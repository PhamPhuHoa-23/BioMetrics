"""Apply the PREREG.md rules to diag.json.  python verdict.py diag/diag.json"""
import json
import sys
from collections import Counter

R = json.load(open(sys.argv[1]))
RINGS = range(1, 17)
mean = lambda v: sum(v) / len(v)
real = list(R["real_live"])
out = {"anchors": {}, "models": {}}
A = out["anchors"]
A["A1_identity_max"] = max(m["anchor_identity_max_diff"] for m in R["models"].values())
for n, p in R["planted"].items():
    A[n] = {"clean_auc": p["removal"]["clean"]["auc"],
            "removal_d_error": {b: round(p["removal"]["bands"][b]["d_error"], 3) for b in RINGS},
            "insertion_flagged": {b: round(p["insertion"]["single"][b]["flagged"], 3) for b in RINGS}}
s = A["single_ring_10"]
top = lambda d: max(d, key=d.get)
A["A2_pass"] = s["clean_auc"] >= 0.99 and top(s["removal_d_error"]) == 10 and top(s["insertion_flagged"]) == 10
A["A4_null_flagged_max"] = max(m["donor"][f"null_synth_live|{k}"]["all_rings"]["flagged"] for m in R["models"].values() for k in ("amplitude", "energy"))
A["A5_auc_min"] = min(m["removal"]["clean"]["auc"] for m in R["models"].values())
A["A5_jpeg75_flagged"] = {n: m["paired"]["jpeg75"]["all_bands"]["flagged"] for n, m in R["models"].items()}

for tag in sorted({n.rsplit("_s", 1)[0] for n in R["models"]}):
    ms = [m for n, m in R["models"].items() if n.rsplit("_s", 1)[0] == tag]
    need = 2 * len(ms) / 3
    blind = {}
    for d in ["jpeg75"] + [f"{g}|{k}" for g in real for k in ("amplitude", "energy")]:
        cnt = Counter()
        for m in ms:
            x = m["paired"][d] if d == "jpeg75" else m["donor"][d]
            ref = [x["before"]["flagged"]] * 17 if d == "jpeg75" else [v["flagged"] for v in m["donor"]["null_synth_live|" + d.split("|")[1]]["single"]]
            for b in RINGS:
                if x["single"][b]["flagged"] - ref[b] >= 0.10 and m["removal"]["bands"][b]["d_error"] <= 0.01:
                    cnt[b] += 1
        blind[d] = dict(cnt)
    d1 = "supported" if any(c >= need for v in blind.values() for c in v.values()) else "refuted" if not any(blind.values()) else "inconclusive"
    lift, drop = {}, {}
    for k in ("amplitude", "energy"):
        lift[k] = {g: [m["donor"][f"{g}|{k}"]["all_rings"]["flagged"] - m["donor"][f"null_synth_live|{k}"]["all_rings"]["flagged"] for m in ms] for g in real}
        drop[k] = {g: [m["rescue"][f"{g}|{k}"]["before"]["flagged"] - m["rescue"][f"{g}|{k}"]["all_rings"]["flagged"] for m in ms] for g in real}
    ok = lambda t, c: {k: sum(sum(v >= c for v in t[k][g]) >= need for g in real) >= 2 * len(real) / 3 for k in t}
    o = {"n_seeds": len(ms), "D1_blind_spot": d1, "D1_blind_rings": blind, "D2_cause": ok(lift, 0.30), "D2_cause_lift": lift,
         "D2_rescue": ok(drop, 0.20), "D2_rescue_drop": drop,
         "real_live_flagged": {g: [m["rescue"][f"{g}|energy"]["before"]["flagged"] for m in ms] for g in real},
         "codec_auc": {c: [m["codec_auc"][c] for m in ms] for c in ("jpeg95", "jpeg75")}}
    if "dfm_repair" in ms[0]:
        o["D3_jpeg75_flagged_by_disc"] = {k: mean([m["dfm_repair"][k]["live_jpeg75"]["flagged"] for m in ms]) for k in ms[0]["dfm_repair"]}
        o["D3_supported"] = min(o["D3_jpeg75_flagged_by_disc"].values()) >= 0.80
    e, am = (mean([v for g in real for v in lift[k][g]]) for k in ("energy", "amplitude"))
    o["dfi_mode"] = "energy" if e >= 0.5 * am else "amplitude"
    out["models"][tag] = o
if "fsl_official" in out["models"]:
    f = out["models"]["fsl_official"]
    out["gate_to_improvement"] = bool(A["A2_pass"] and f["D1_blind_spot"] != "refuted" and any(f["D2_cause"].values()))
print(json.dumps(out, indent=1))
