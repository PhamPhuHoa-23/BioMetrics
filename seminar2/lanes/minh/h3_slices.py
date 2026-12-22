"""H3 reported-not-gated numbers (H3_PREREG.md): per-slice AUC on Unidata/Axon and share of live video frames scored as spoof.

Slice definitions are the ones in error_analysis.py (E1), so the two can be compared.

  python seminar2/lanes/minh/h3_slices.py --json-out seminar2/lanes/minh/h3/slices.json
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from error_analysis import VID, auc

H3 = Path(__file__).resolve().parent / "h3"
SEEDS = (2022, 2023, 2024)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--dir", type=Path, default=H3)
    ap.add_argument("--arm", default="fsl_simps")
    a = ap.parse_args()
    arms = ("fsl_official", a.arm)
    out = {}
    for arm in arms:
        acc = {k: [] for k in ("auc_livevideo_vs_replay", "auc_livevideo_vs_print", "auc_liveimage_vs_mannequin",
                               "share_live_video_scored_spoof", "share_live_image_scored_spoof")}
        for s in SEEDS:
            d = a.dir / f"{arm}_s{s}"
            p = json.loads(gzip.open(d / "predictions.json.gz").read())
            r = json.loads((d / "results.json").read_text(encoding="utf-8"))
            assert bool(r.get("sim_per_sample", False)) == (arm != "fsl_official")
            thr = r["checkpoints"]["final"]["dev_eer_threshold"]
            it = p["crossdata_unidata_axon"]
            y = np.array([0 if x["type"] == "live" else 1 for x in it])
            sc = np.array([x["scores"]["final"] for x in it])
            fm = np.array(["video" if x["file"].lower().endswith(VID) else "image" for x in it])
            ty = np.array([x["type"] for x in it])
            lv, li = (ty == "live") & (fm == "video"), (ty == "live") & (fm == "image")
            acc["auc_livevideo_vs_replay"].append(auc(y, sc, lv | (ty == "replay_screen")))
            acc["auc_livevideo_vs_print"].append(auc(y, sc, lv | (ty == "print_a4") | (ty == "print_cutout")))
            acc["auc_liveimage_vs_mannequin"].append(auc(y, sc, li | (ty == "mask_3d_mannequin")))
            acc["share_live_video_scored_spoof"].append(float((sc[lv] >= thr).mean()))
            acc["share_live_image_scored_spoof"].append(float((sc[li] >= thr).mean()))
        out[arm] = {k: {"per_seed": [round(x, 4) for x in v], "mean": round(float(np.mean(v)), 4)} for k, v in acc.items()}
    for k in out[arms[0]]:
        print(f"{k:32s} " + "  ".join(f"{arm} {out[arm][k]['mean']:.4f} {out[arm][k]['per_seed']}" for arm in arms))
    if a.json_out:
        a.json_out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
