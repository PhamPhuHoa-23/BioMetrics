"""Error analysis of the six E1 runs (fsl_official and erm, seeds 2022 to 2024, checkpoint final).

Reads seminar2/lanes/minh/e1/s<seed>/<model>_s<seed>/{predictions.json.gz,results.json} (pulled by aggregate_m4.sh,
the .gz files are not committed) and writes error_analysis/summary.json. Every number quoted in
seminar2/notes/error_analysis_e1.md comes from that file.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
E1 = HERE / "e1"
OUT = HERE / "error_analysis"
VID = (".mp4", ".mov", ".avi", ".webm")
SEEDS = (2022, 2023, 2024)
MODELS = ("erm", "fsl_official")


def auc(y, s, mask=None):
    y, s = np.asarray(y), np.asarray(s)
    if mask is not None:
        y, s = y[mask], s[mask]
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) > 1 else None


def main() -> None:
    OUT.mkdir(exist_ok=True)
    S: dict = {}
    for m in MODELS:
        ua = {k: [] for k in ("auc_all", "auc_video_only", "auc_image_only", "auc_livevideo_vs_replay",
                              "auc_liveimage_vs_mannequin", "auc_livevideo_vs_print", "median_live_video", "median_live_image")}
        types: dict = {}
        nu = {"auc": [], "live_above_0.5": [], "spoof_above_0.5": [], "live_ge_0.9999": [], "spoof_ge_0.9999": []}
        ua_hit: dict = {}
        for s in SEEDS:
            d = E1 / f"s{s}" / f"{m}_s{s}"
            p = json.loads(gzip.open(d / "predictions.json.gz").read())
            r = json.loads((d / "results.json").read_text(encoding="utf-8"))
            thr = r["checkpoints"]["final"]["dev_eer_threshold"]
            it = p["crossdata_unidata_axon"]
            y = np.array([0 if x["type"] == "live" else 1 for x in it])
            sc = np.array([x["scores"]["final"] for x in it])
            fm = np.array(["video" if x["file"].lower().endswith(VID) else "image" for x in it])
            ty = np.array([x["type"] for x in it])
            ua["auc_all"].append(auc(y, sc))
            ua["auc_video_only"].append(auc(y, sc, fm == "video"))
            ua["auc_image_only"].append(auc(y, sc, fm == "image"))
            ua["auc_livevideo_vs_replay"].append(auc(y, sc, ((ty == "live") & (fm == "video")) | (ty == "replay_screen")))
            ua["auc_liveimage_vs_mannequin"].append(auc(y, sc, ((ty == "live") & (fm == "image")) | (ty == "mask_3d_mannequin")))
            ua["auc_livevideo_vs_print"].append(auc(y, sc, ((ty == "live") & (fm == "video")) | (ty == "print_a4") | (ty == "print_cutout")))
            ua["median_live_video"].append(float(np.median(sc[(ty == "live") & (fm == "video")])))
            ua["median_live_image"].append(float(np.median(sc[(ty == "live") & (fm == "image")])))
            for t in sorted(set(ty.tolist())):
                for f in ("image", "video"):
                    sel = (ty == t) & (fm == f)
                    if not sel.any():
                        continue
                    e = types.setdefault(f"{t}|{f}", {"n": int(sel.sum()), "median": [], "detected_at_dev_thr": []})
                    e["median"].append(float(np.median(sc[sel])))
                    e["detected_at_dev_thr"].append(float((sc[sel] >= thr).mean()))
            nn = p["crossdata_nuaa"]
            yn = np.array([0 if x["type"] == "live" else 1 for x in nn])
            sn = np.array([x["scores"]["final"] for x in nn])
            nu["auc"].append(auc(yn, sn))
            nu["live_above_0.5"].append(float((sn[yn == 0] > 0.5).mean()))
            nu["spoof_above_0.5"].append(float((sn[yn == 1] > 0.5).mean()))
            nu["live_ge_0.9999"].append(float((sn[yn == 0] >= 0.9999).mean()))
            nu["spoof_ge_0.9999"].append(float((sn[yn == 1] >= 0.9999).mean()))
        mean = lambda v: float(np.mean(v))  # noqa: E731
        S[m] = {
            "unidata_axon": {k: mean(v) for k, v in ua.items()},
            "unidata_axon_per_type": {k: {"n": v["n"], "median_score": mean(v["median"]),
                                          "share_scored_spoof_at_dev_threshold": mean(v["detected_at_dev_thr"])} for k, v in types.items()},
            "nuaa": {k: mean(v) for k, v in nu.items()},
        }
        pa = {}
        for s in SEEDS:
            r = json.loads((E1 / f"s{s}" / f"{m}_s{s}" / "results.json").read_text(encoding="utf-8"))
            t = r["checkpoints"]["final"]["test_report"]["iso_30107_3"]
            for k, v in t["per_attack_apcer"].items():
                pa.setdefault(k, []).append(v)
            pa.setdefault("bpcer", []).append(t["bpcer"])
        S[m]["synthaspoof_test_per_attack_apcer_per_seed"] = pa
    (OUT / "summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print(json.dumps({m: S[m]["unidata_axon"] for m in MODELS}, indent=1))


if __name__ == "__main__":
    main()
