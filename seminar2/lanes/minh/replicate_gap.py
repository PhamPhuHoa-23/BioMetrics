"""Same code, same seed, four Kaggle kernels (E1, K3, H3, E2): how far does fsl_official AUC move?

  python seminar2/lanes/minh/replicate_gap.py --json-out seminar2/lanes/minh/e2/replicate_gap.json

This is the run-to-run noise floor that any single-change difference has to clear.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

LANES = Path(__file__).resolve().parents[1]
SOURCES = {
    "E1": LANES / "minh/e1/summary.json",
    "K3": LANES / "minh/k3/summary.json",
    "H3": LANES / "minh/h3/summary.json",
    "E2": LANES / "minh/e2/summary.json",
}
SPLITS = ("test", "crossdata_unidata_axon", "crossdata_nuaa")
SEEDS = (2022, 2023, 2024)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    per = {k: json.loads(p.read_text(encoding="utf-8"))["per_config"]["fsl_official"] for k, p in SOURCES.items()}
    out = {"per_kernel": {}, "max_same_seed_gap": {}, "mean_same_seed_gap": {}}
    for split in SPLITS:
        out["per_kernel"][split] = {k: per[k][split]["auc_per_seed"] for k in per}
        gaps = [abs(per[x][split]["auc_per_seed"][i] - per[y][split]["auc_per_seed"][i])
                for x, y in itertools.combinations(per, 2) for i in range(len(SEEDS))]
        out["max_same_seed_gap"][split] = round(max(gaps), 4)
        out["mean_same_seed_gap"][split] = round(sum(gaps) / len(gaps), 4)
        print(split, out["per_kernel"][split], "max gap", out["max_same_seed_gap"][split],
              "mean gap", out["mean_same_seed_gap"][split])
    if a.json_out:
        a.json_out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
