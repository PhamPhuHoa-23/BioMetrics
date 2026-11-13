"""Cross-dataset AUC for every NUAA checkpoint seed, and the FSL minus ResNet-18 difference across seeds.

  python3 seminar2/results/crossdata_allseeds_20261113/bootstrap.py

Two sources of uncertainty: which seed was trained, and which test samples were drawn. The CI for an arm mean (and for
the paired FSL minus ResNet-18 difference) resamples both: seeds with replacement (paired by seed number for the
difference), then live and spoof samples with replacement, B=2000, seed 0.
"""
import json
import random
import statistics as st
from pathlib import Path

import numpy as np

D = Path(__file__).parent
items = json.loads((D / "crossdata_results.json").read_text())["items"]
NUAA = json.loads((D.parent / "nuaa_seeds_20261113/summary.json").read_text())["arms"]
GROUPS = {"print_a4": ["print_a4"], "print_cutout": ["print_cutout"], "replay_screen": ["replay_screen"],
          "mask_3d_mannequin": ["mask_3d_mannequin"],
          "all_attacks": ["print_a4", "print_cutout", "replay_screen", "mask_3d_mannequin"]}
ARMS = {f"{p}_{w}": (p, w) for p in ("fsl", "erm", "fslk4") for w in ("best", "final")}
names = sorted(items[0]["scores"])
seeds = {a: sorted(int(n.rsplit("_s", 1)[1]) for n in names if n.startswith(f"{p}_nuaa_{w}_s")) for a, (p, w) in ARMS.items()}
live_idx = [i for i, r in enumerate(items) if r["type"] == "live"]
S = {n: np.array([r["scores"][n] for r in items], dtype=float) for n in names}


def auc(scores, spoof, live):
    s, l = scores[spoof], scores[live]
    return float(((s[:, None] > l[None, :]) + 0.5 * (s[:, None] == l[None, :])).mean())


def key(arm, seed):
    p, w = ARMS[arm]
    return f"{p}_nuaa_{w}_s{seed}"


out = {"B": 2000, "seed": 0, "seeds": seeds, "per_model": {}, "arms": {}, "paired": {}}
rng = random.Random(0)
for g, types in GROUPS.items():
    spoof_idx = np.array([i for i, r in enumerate(items) if r["type"] in types])
    live = np.array(live_idx)
    for n in names:
        out["per_model"].setdefault(n, {})[g] = round(auc(S[n], spoof_idx, live), 3)
    boot_items = [(np.array([rng.choice(spoof_idx) for _ in spoof_idx]), np.array([rng.choice(live) for _ in live]))
                  for _ in range(out["B"])]
    for arm, ss in seeds.items():
        if not ss:
            continue
        vals = [out["per_model"][key(arm, s)][g] for s in ss]
        bm = []
        for sp, lv in boot_items:
            pick = [rng.choice(ss) for _ in ss]
            bm.append(st.mean(auc(S[key(arm, s)], sp, lv) for s in pick))
        bm.sort()
        out["arms"].setdefault(arm, {})[g] = {
            "mean": round(st.mean(vals), 3), "sd": round(st.stdev(vals), 3) if len(vals) > 1 else None,
            "min": min(vals), "max": max(vals), "ci95": [round(bm[int(.025 * len(bm))], 3), round(bm[int(.975 * len(bm)) - 1], 3)]}
    for w in ("best", "final"):
        common = sorted(set(seeds[f"fsl_{w}"]) & set(seeds[f"erm_{w}"]))
        if not common:
            continue
        diffs = [out["per_model"][key(f"fsl_{w}", s)][g] - out["per_model"][key(f"erm_{w}", s)][g] for s in common]
        bd = []
        for sp, lv in boot_items:
            pick = [rng.choice(common) for _ in common]
            bd.append(st.mean(auc(S[key(f"fsl_{w}", s)], sp, lv) - auc(S[key(f"erm_{w}", s)], sp, lv) for s in pick))
        bd.sort()
        out["paired"].setdefault(f"fsl_minus_erm_{w}", {"seeds": common})[g] = {
            "mean": round(st.mean(diffs), 3), "fsl_better_seeds": sum(d > 0 for d in diffs),
            "ci95": [round(bd[int(.025 * len(bd))], 3), round(bd[int(.975 * len(bd)) - 1], 3)]}

at_half = {}
for n in names:
    sc = S[n]
    sp = np.array([i for i, r in enumerate(items) if r["type"] != "live"])
    at_half[n] = {"apcer": round(float((sc[sp] < 0.5).mean()) * 100, 1), "bpcer": round(float((sc[live_idx] >= 0.5).mean()) * 100, 1)}
out["at_0.5"] = at_half

link = []
for arm, (p, w) in ARMS.items():
    nuaa_arm = {"fsl": "fsl", "erm": "erm", "fslk4": "fslk4"}[p]
    for s in seeds[arm]:
        ps = NUAA[nuaa_arm]["per_seed"].get(str(s)) or NUAA[nuaa_arm]["per_seed"].get(s)
        if ps:
            link.append({"model": key(arm, s), "nuaa_hter": ps[f"{w}_hter"], "cross_auc": out["per_model"][key(arm, s)]["all_attacks"]})
x = np.array([r["nuaa_hter"] for r in link]); y = np.array([r["cross_auc"] for r in link])
out["nuaa_vs_cross"] = {"n": len(link), "pearson_r": round(float(np.corrcoef(x, y)[0, 1]), 3), "rows": link}

(D / "bootstrap_ci.json").write_text(json.dumps(out, indent=1) + "\n")
for arm, v in out["arms"].items():
    print(arm, len(seeds[arm]), {g: (v[g]["mean"], v[g]["sd"], v[g]["ci95"]) for g in ("all_attacks", "print_a4", "mask_3d_mannequin")})
for k, v in out["paired"].items():
    print(k, v["seeds"], {g: v[g] for g in ("all_attacks",)})
print("nuaa HTER vs cross AUC r =", out["nuaa_vs_cross"]["pearson_r"], "n =", out["nuaa_vs_cross"]["n"])
