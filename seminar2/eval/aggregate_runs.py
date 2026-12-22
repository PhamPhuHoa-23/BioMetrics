"""Aggregate multi-seed SynthASpoof runs with two-level (seed + sample) bootstrap and ROC/DET plots."""
from __future__ import annotations

import argparse
import gzip
import json
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.eval.metrics import paired_cluster_bootstrap_ci
from seminar2.eval.plots import compute_roc_det_curves, plot_det_curves, plot_roc_curves


def aggregate_runs(
    run_dirs: Sequence[Path],
    *,
    checkpoint: str = "final",
    split: str = "test",
    plot_dir: Path | None = None,
) -> dict[str, Any]:
    """Aggregate per-seed results.json and predictions.json.gz across models."""
    by_model: dict[str, list[tuple[int, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for rdir in run_dirs:
        res_p = rdir / "results.json"
        if not res_p.exists():
            continue
        res = json.loads(res_p.read_text(encoding="utf-8"))
        pred_p = rdir / "predictions.json.gz"
        preds = json.loads(gzip.open(pred_p, "rt", encoding="utf-8").read()) if pred_p.exists() else {}
        by_model[res["model"]].append((int(res["seed"]), res, preds))

    models_summary: dict[str, Any] = {}
    roc_curves: list[dict[str, Any]] = []

    for mname, entries in sorted(by_model.items()):
        entries.sort(key=lambda x: x[0])
        seeds = [s for s, _, _ in entries]
        aucs, hters, worst_apcers, bpcers, acers = [], [], [], [], []
        per_seed_rows = []
        y_ref: list[int] | None = None
        score_rows: list[list[float]] = []
        item_ref: list[Any] | None = None
        used_seeds: list[int] = []
        pred_seeds: list[int] = []

        for s, res, preds in entries:
            y_cur: list[int] | None = None
            if split == "crossdata_unidata_axon":
                cd = res.get("crossdata_unidata_axon")
                rep = cd["reports"][checkpoint]["at_dev_threshold"] if (cd and checkpoint in cd.get("reports", {})) else None
                cd_items = preds.get("crossdata_unidata_axon", [])
                if cd_items:
                    y_cur = [0 if r["type"] == "live" else 1 for r in cd_items]
                    sc_cur = [float(r["scores"][checkpoint]) for r in cd_items]
                    items_cur = [[r["type"], r.get("source"), r.get("id"), r.get("file")] for r in cd_items]
            else:
                rep = res["checkpoints"][checkpoint][f"{split}_report"]
                sp_blob = preds.get(checkpoint, {}).get(split)
                if sp_blob:
                    y_cur = items_cur = sp_blob["y"]
                    sc_cur = sp_blob["scores"]
            if y_cur is not None:
                if item_ref is not None and items_cur != item_ref:
                    raise ValueError(f"{mname} seed {s}: test items differ from the earlier seeds")
                y_ref, item_ref = y_cur, items_cur
                score_rows.append(sc_cur)
                pred_seeds.append(s)

            if rep is None:
                continue
            used_seeds.append(s)
            aucs.append(float(rep["auc"]))
            hters.append(float(rep["hter"]))
            worst_apcers.append(float(rep["iso_30107_3"]["worst_case_apcer"]))
            bpcers.append(float(rep["iso_30107_3"]["bpcer"]))
            acers.append(float(rep["iso_30107_3"]["iso_acer"]))
            per_seed_rows.append(
                {
                    "seed": s,
                    "auc": round(float(rep["auc"]), 4),
                    "hter": round(float(rep["hter"]), 4),
                    "bpcer": round(float(rep["iso_30107_3"]["bpcer"]), 4),
                    "worst_apcer": round(float(rep["iso_30107_3"]["worst_case_apcer"]), 4),
                    "worst_types": rep["iso_30107_3"]["worst_attack_types"],
                    "acer": round(float(rep["iso_30107_3"]["iso_acer"]), 4),
                }
            )

        def _ms(xs: list[float]) -> tuple[float | None, float | None]:
            if not xs:
                return None, None
            return round(stats.mean(xs), 4), round(stats.stdev(xs), 4) if len(xs) > 1 else 0.0

        auc_m, auc_s = _ms(aucs)
        hter_m, hter_s = _ms(hters)
        wa_m, wa_s = _ms(worst_apcers)
        bp_m, bp_s = _ms(bpcers)
        ac_m, ac_s = _ms(acers)
        models_summary[mname] = {
            "n_seeds": len(used_seeds),
            "seeds": used_seeds,
            "seeds_without_report": [x for x in seeds if x not in used_seeds],
            "auc_mean": auc_m,
            "auc_sd": auc_s,
            "hter_mean": hter_m,
            "hter_sd": hter_s,
            "bpcer_mean": bp_m,
            "bpcer_sd": bp_s,
            "worst_apcer_mean": wa_m,
            "worst_apcer_sd": wa_s,
            "acer_mean": ac_m,
            "acer_sd": ac_s,
            "per_seed": per_seed_rows,
            "_y": y_ref,
            "_items": item_ref,
            "_pred_seeds": pred_seeds,
            "_scores": score_rows,
        }
        if y_ref is not None and score_rows and len(set(y_ref)) == 2:
            mat = np.asarray(score_rows, dtype=np.float64)
            mean_c = compute_roc_det_curves(y_ref, mat.mean(axis=0), score_is_spoof=True)
            faint = [compute_roc_det_curves(y_ref, row, score_is_spoof=True) for row in mat] if len(score_rows) > 1 else []
            roc_curves.append(
                {
                    "label": f"{mname} ({len(score_rows)} seeds)",
                    **mean_c,
                    "faint_curves": faint,
                }
            )

    # Two-level seed+image paired bootstrap for every model pair sharing seeds
    paired: dict[str, Any] = {}
    mnames = sorted(models_summary)
    for i in range(len(mnames)):
        for j in range(i + 1, len(mnames)):
            ma, mb = mnames[i], mnames[j]
            da, db = models_summary[ma], models_summary[mb]
            if da["_pred_seeds"] == db["_pred_seeds"] and da["_scores"] and db["_scores"]:
                if da["_items"] == db["_items"]:
                    paired[f"{ma}_minus_{mb}"] = paired_cluster_bootstrap_ci(
                        da["_y"], da["_scores"], db["_scores"], n_boot=2000, seed=0, score_is_spoof=True
                    )

    if plot_dir is not None and roc_curves:
        plot_roc_curves(
            roc_curves,
            plot_dir / f"roc_{split}_{checkpoint}.png",
            title=f"Multi-Seed ROC ({split}, {checkpoint})",
        )
        plot_det_curves(
            roc_curves,
            plot_dir / f"det_{split}_{checkpoint}.png",
            title=f"Multi-Seed DET ({split}, {checkpoint})",
        )

    clean_models = {k: {fk: fv for fk, fv in v.items() if not fk.startswith("_")} for k, v in models_summary.items()}
    return {
        "checkpoint": checkpoint,
        "split": split,
        "models": clean_models,
        "paired_two_level_bootstrap": paired,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate multi-seed SynthASpoof runs.")
    ap.add_argument("run_dirs", nargs="+", type=Path, help="Run directories containing results.json")
    ap.add_argument("--checkpoint", default="final", choices=["final", "best_dev"])
    ap.add_argument("--split", default="test", choices=["dev", "test", "crossdata_unidata_axon"])
    ap.add_argument("--plot-dir", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    out = aggregate_runs(args.run_dirs, checkpoint=args.checkpoint, split=args.split, plot_dir=args.plot_dir)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
