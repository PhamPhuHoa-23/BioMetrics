"""HTER and worst-case APCER at the dev-EER threshold, per configuration, from results.json files.

  python seminar2/lanes/minh/hter_table.py seminar2/lanes/minh/k3/runs/*_s20* --json-out seminar2/lanes/minh/k3/hter.json
  python seminar2/lanes/minh/hter_table.py seminar2/lanes/minh/h3/*_s20* --tag-from-sim --json-out h3_hter.json

Also writes the same-seed control AUC across kernels when --replicates is given (E1, K3, H3 summary.json files).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path


def tag_of(d: Path, res: dict, from_sim: bool) -> str:
    if from_sim:
        return "fsl_simps" if res.get("sim_per_sample") else "fsl_official"
    return re.sub(r"_s\d{4}$", "", d.name)


def report(res: dict, split: str) -> dict:
    if split == "test":
        return res["checkpoints"]["final"]["test_report"]
    return res[split]["reports"]["final"]["at_dev_threshold"]


def worst_apcer(r: dict) -> float:
    return r["iso_30107_3"]["worst_case_apcer"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--tag-from-sim", action="store_true")
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()
    vals: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for d in sorted(a.run_dirs):
        res = json.loads((d / "results.json").read_text(encoding="utf-8"))
        tag = tag_of(d, res, a.tag_from_sim)
        for split in ("test", "crossdata_unidata_axon", "crossdata_nuaa"):
            r = report(res, split)
            vals[tag][split]["hter"].append(r["hter"])
            vals[tag][split]["worst_apcer"].append(worst_apcer(r))
    out = {}
    print("| Config | Split | Seeds | HTER % | Worst-case APCER % |")
    print("|---|---|---:|---:|---:|")
    for tag in sorted(vals):
        out[tag] = {}
        for split, m in vals[tag].items():
            row = {}
            for k, v in m.items():
                row[k + "_per_seed"] = [round(x, 6) for x in v]
                row[k + "_mean"] = st.mean(v)
                row[k + "_sd"] = st.stdev(v) if len(v) > 1 else 0.0
            out[tag][split] = row
            print(f"| {tag} | {split} | {len(m['hter'])} | {100*row['hter_mean']:.2f} ± {100*row['hter_sd']:.2f} "
                  f"| {100*row['worst_apcer_mean']:.2f} ± {100*row['worst_apcer_sd']:.2f} |")
    if a.json_out:
        a.json_out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
