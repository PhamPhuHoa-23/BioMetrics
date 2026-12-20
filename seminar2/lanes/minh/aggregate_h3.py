"""H3 aggregation (seminar2/lanes/minh/H3_PREREG.md): fsl_simps versus the same-kernel fsl_official control.

Both arms store model "fsl_official" in results.json (the kernel passed --sim-per-sample without --run-tag), so the arm
is taken from results.json "sim_per_sample" and cross-checked against the run folder name. Pairing, strata and
bootstrap are lane Kiet's aggregate_k3.py, unchanged. Also applies gate G2 and writes the verdicts.

  python seminar2/lanes/minh/aggregate_h3.py seminar2/lanes/minh/h3/*_s20* --json-out seminar2/lanes/minh/h3/summary.json \
      --md-out seminar2/lanes/minh/h3/TABLE.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lanes" / "kiet" / "ablation"))
import aggregate_k3 as k3  # noqa: E402


def load_runs(run_dirs):
    by_tag = defaultdict(dict)
    for d in run_dirs:
        res = json.loads((d / "results.json").read_text(encoding="utf-8"))
        flag = bool(res.get("sim_per_sample", False))
        tag = "fsl_simps" if flag else "fsl_official"
        if not d.name.startswith(tag + "_s"):
            raise ValueError(f"folder {d.name} disagrees with results.json sim_per_sample={flag}")
        if res["model"] != "fsl_official" or res["steps"] != 4000 or res["split_seed"] != 2022:
            raise ValueError(f"protocol mismatch: {d}")
        seed = int(res["seed"])
        if seed in by_tag[tag]:
            raise ValueError(f"two runs for {tag} seed {seed}")
        by_tag[tag][seed] = d
    if set(by_tag) != {"fsl_simps", "fsl_official"} or any(set(v) != {2022, 2023, 2024} for v in by_tag.values()):
        raise ValueError(f"need both arms x seeds 2022-2024; found { {t: sorted(v) for t, v in by_tag.items()} }")
    return by_tag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--md-out", type=Path)
    a = ap.parse_args()
    k3.load_runs = load_runs
    s = k3.aggregate(a.run_dirs, "fsl_official", "final", a.n_boot)
    md = k3.to_markdown(s)
    s["h3_note"] = "gates in seminar2/lanes/minh/H3_PREREG.md; G2 and G3 are read from per_config and paired by hand in RESULT.md"
    print(md)
    if a.json_out:
        a.json_out.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.md_out:
        a.md_out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
