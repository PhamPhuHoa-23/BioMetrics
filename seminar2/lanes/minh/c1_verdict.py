"""Apply the C1_PREREG.md decision rule to c1/c1_probe.json; writes c1/verdict.json and prints a table.

  python seminar2/lanes/minh/c1_verdict.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

C1 = Path(__file__).resolve().parent / "c1"


def main() -> int:
    d = json.loads((C1 / "c1_probe.json").read_text(encoding="utf-8"))
    runs = {k: v for k, v in d["runs"].items() if "error" not in v}
    if len(runs) != 6:
        raise SystemExit(f"expected 6 runs, got {sorted(d['runs'])}")
    bad = {k: v["conditions"]["clean"]["auc"] for k, v in runs.items() if v["conditions"]["clean"]["auc"] < 0.99}
    out = {"validity_clean_auc_ok": not bad, "clean_auc_below_0.99": bad, "delta_pp": {}, "mean_delta_pp": {}}
    conds = d["conditions"]
    for c in conds:
        dl = {k: 100 * (v["conditions"][c]["live_flagged"] - v["conditions"]["clean"]["live_flagged"]) for k, v in runs.items()}
        out["delta_pp"][c] = dl
        out["mean_delta_pp"][c] = float(np.mean(list(dl.values())))
    key = ("jpeg30", "h264_crf35")
    md = out["mean_delta_pp"]
    sup = all(md[c] >= 10 and sum(v > 0 for v in out["delta_pp"][c].values()) >= 5 and md[c] > md["down2x"] for c in key)
    ref = all(md[c] < 2 for c in key)
    out["verdict"] = "infra failure" if bad else ("H1 supported" if sup else ("H1 refuted" if ref else "inconclusive"))
    (C1 / "verdict.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("| condition | " + " | ".join(sorted(runs)) + " | mean Δ pp |")
    print("|---" * (len(runs) + 2) + "|")
    for c in conds:
        row = [f"{100 * runs[k]['conditions'][c]['live_flagged']:.1f}" for k in sorted(runs)]
        print(f"| {c} | " + " | ".join(row) + f" | {md[c]:+.1f} |")
    print("verdict:", out["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
