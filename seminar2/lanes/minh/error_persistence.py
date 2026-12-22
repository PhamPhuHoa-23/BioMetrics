"""Are the cross-domain errors of E1 random or always the same items?

For every Unidata/Axon item, count in how many of the three seeds it is misclassified at that seed's dev-EER threshold,
and compare the "wrong in all three" share with what independent errors at the same rates would give.
Output: error_analysis/persistence.json.  Needs the E1 predictions (not in git).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (2022, 2023, 2024)
VIDEO = {"mp4", "mov", "3gp", "avi"}


def main() -> None:
    out, always = {}, {}
    for model in ("erm", "fsl_official"):
        wrong = []
        for seed in SEEDS:
            d = HERE / "e1" / f"s{seed}" / f"{model}_s{seed}"
            items = json.loads(gzip.open(d / "predictions.json.gz").read())["crossdata_unidata_axon"]
            thr = json.loads((d / "results.json").read_text())["checkpoints"]["final"]["dev_eer_threshold"]
            flagged = np.array([x["scores"]["final"] >= thr for x in items])
            attack = np.array([x["type"] != "live" for x in items])
            wrong.append(flagged != attack)
        w = np.array(wrong)
        video = np.array([x["file"].rsplit(".", 1)[-1].lower() in VIDEO for x in items])
        always[model] = w.all(0)
        groups = {"live, image": ~attack & ~video, "live, video": ~attack & video,
                  "attack, image": attack & ~video, "attack, video": attack & video}
        out[model] = {g: {"n": int(m.sum()), "error_rate_per_seed": [round(float(r[m].mean()), 3) for r in w],
                          "wrong_in_0_1_2_3_seeds": np.bincount(w[:, m].sum(0), minlength=4).tolist(),
                          "expected_wrong_in_all_if_independent": round(float(m.sum() * np.prod([r[m].mean() for r in w])), 1)}
                      for g, m in groups.items() if m.any()}
    both = always["erm"] & always["fsl_official"]
    out["always_wrong"] = {"erm": int(always["erm"].sum()), "fsl_official": int(always["fsl_official"].sum()), "both": int(both.sum()),
                           "both_expected_if_unrelated": round(float(always["erm"].mean() * always["fsl_official"].mean() * len(both)), 1),
                           "n_items": len(both)}
    (HERE / "error_analysis" / "persistence.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
