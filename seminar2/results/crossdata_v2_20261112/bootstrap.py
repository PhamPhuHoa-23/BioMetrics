"""Per-model AUC with bootstrap 95% CI, and the paired FSL minus ResNet-18 AUC difference.

  python3 seminar2/results/crossdata_v2_20261112/bootstrap.py
"""
import json
import random
from pathlib import Path

D = Path(__file__).parent
items = json.loads((D / "crossdata_results.json").read_text())["items"]
MODELS = ["fsl_nuaa_best_s2022", "fsl_nuaa_final_s2022", "erm_nuaa_best_s2022"]
GROUPS = {"print_a4": ["print_a4"], "print_cutout": ["print_cutout"], "replay_screen": ["replay_screen"],
          "mask_3d_mannequin": ["mask_3d_mannequin"],
          "all_attacks": ["print_a4", "print_cutout", "replay_screen", "mask_3d_mannequin"]}
live = [r for r in items if r["type"] == "live"]


def auc(pos, neg):
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


rng = random.Random(0)
B = 2000
out = {"B": B, "seed": 0, "note": "AUC of spoof vs live; resample live and spoof sets separately; paired = same resample for both models",
       "models": {}, "paired_fsl_best_minus_erm": {}}
for g, types in GROUPS.items():
    spoof = [r for r in items if r["type"] in types]
    boots = {m: [] for m in MODELS}
    for _ in range(B):
        ls = [rng.choice(live) for _ in live]
        ss = [rng.choice(spoof) for _ in spoof]
        for m in MODELS:
            boots[m].append(auc([r["scores"][m] for r in ss], [r["scores"][m] for r in ls]))
    for m in MODELS:
        b = sorted(boots[m])
        out["models"].setdefault(m, {})[g] = {
            "auc": round(auc([r["scores"][m] for r in spoof], [r["scores"][m] for r in live]), 3),
            "ci95": [round(b[int(0.025 * B)], 3), round(b[int(0.975 * B) - 1], 3)]}
    diff = sorted(x - y for x, y in zip(boots["fsl_nuaa_best_s2022"], boots["erm_nuaa_best_s2022"]))
    out["paired_fsl_best_minus_erm"][g] = {
        "diff": round(out["models"]["fsl_nuaa_best_s2022"][g]["auc"] - out["models"]["erm_nuaa_best_s2022"][g]["auc"], 3),
        "ci95": [round(diff[int(0.025 * B)], 3), round(diff[int(0.975 * B) - 1], 3)]}
(D / "bootstrap_ci.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
