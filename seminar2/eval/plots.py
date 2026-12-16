"""ROC and DET curve plotting for Face Anti-Spoofing (FAS) evaluation.

Generates publication-ready PNG figures matching ISO/IEC 19795-1 and
ISO/IEC 30107-3 conventions:
  - ROC curves (TPR vs FPR, highlighting operating points at FPR = 1% and 5%).
  - DET curves (BPCER / FNMR vs APCER / FMR on a normal-deviate probit scale,
    with EER diagonal reference).
  - Per-attack-species ROC breakdown exposing single-material failures hidden
    by pooled ROC (Chapter 20, Handbook of Biometrics).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

if __package__:
    from .metrics import (
        _find_eer_threshold,
        _roc_points_for_positive,
        _to_binary_labels,
        _to_spoof_scores,
        roc_auc_exact,
    )
else:
    from metrics import (
        _find_eer_threshold,
        _roc_points_for_positive,
        _to_binary_labels,
        _to_spoof_scores,
        roc_auc_exact,
    )

# Standard biometric DET tick percentages (ISO/IEC 19795-1 / NIST SRE style)
_DET_TICKS_PCT = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0]
_DET_TICKS_PROB = [p / 100.0 for p in _DET_TICKS_PCT]
_DET_TICK_LABELS = ["0.1", "0.5", "1", "2", "5", "10", "20", "40", "60", "80"]
_PALETTE = [
    "#1f5a99",  # deep blue
    "#c94a38",  # brick red
    "#2a8f6f",  # teal green
    "#d4881c",  # amber
    "#6b4c9a",  # slate violet
    "#555555",  # neutral charcoal
]


def compute_roc_det_curves(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    score_is_spoof: bool = True,
) -> dict[str, Any]:
    """Compute ROC (live-accept TAR vs spoof-accept FAR) and DET (APCER vs BPCER).

    Convention:
      - y_true: 0 = live (bona fide), 1 = spoof (presentation attack).
      - ROC axes: x = FAR (APCER, spoof accepted as live), y = TAR (1 - BPCER, live accepted).
      - DET axes: x = APCER (spoof accepted as live), y = BPCER (live rejected as spoof).
    """
    y = _to_binary_labels(y_true)
    s = _to_spoof_scores(scores, score_is_spoof=score_is_spoof)
    live_scores = s[y == 0]
    spoof_scores = s[y == 1]
    if len(live_scores) == 0 or len(spoof_scores) == 0:
        raise ValueError("Both live (0) and spoof (1) samples are required to compute ROC/DET curves")

    # Positive = live (higher = -spoof_score); FPR = APCER (spoof accepted), TPR = TAR = 1 - BPCER
    far, tar, _ = _roc_points_for_positive(-live_scores, -spoof_scores)
    bpcer = 1.0 - tar
    auc = roc_auc_exact(y, s, score_is_spoof=True)
    eer, eer_thr = _find_eer_threshold(y, s)
    return {
        "fpr": far,
        "tpr": tar,
        "apcer": far,
        "bpcer": bpcer,
        "auc": float(auc),
        "eer": float(eer),
        "eer_threshold": float(eer_thr),
    }


def plot_roc_curves(
    curves: Sequence[dict[str, Any]],
    out_path: Path | str,
    *,
    title: str = "ROC Curve (Face Anti-Spoofing)",
    xlabel: str = "False Accept Rate / APCER (Spoof accepted as live)",
    ylabel: str = "True Accept Rate / 1 - BPCER (Live accepted)",
    show_operating_lines: bool = True,
) -> Path:
    """Plot one or more ROC curves and save as a 300-DPI PNG.

    Each item in `curves` must contain keys: `label`, `fpr`, `tpr`, and optional
    `auc`, `color`, `linestyle`, `alpha`, `linewidth`, `faint_curves`.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=300)
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#999999", linewidth=1.0, label="Ngẫu nhiên (AUC = 0.500)")

    if show_operating_lines:
        for ref_fpr, tag in ((0.01, "FAR 1%"), (0.05, "FAR 5%")):
            ax.axvline(ref_fpr, linestyle=":", color="#888888", linewidth=0.9)
            ax.text(ref_fpr + 0.008, 0.04, tag, fontsize=7.5, color="#555555", rotation=90, va="bottom")

    for idx, c in enumerate(curves):
        color = c.get("color", _PALETTE[idx % len(_PALETTE)])
        for sub in c.get("faint_curves", []):
            ax.plot(sub["fpr"], sub["tpr"], color=color, alpha=0.20, linewidth=0.9)
        lbl = c["label"]
        if "auc" in c and c["auc"] is not None:
            lbl = f"{lbl} (AUC = {c['auc']:.3f})"
        ax.plot(
            c["fpr"],
            c["tpr"],
            label=lbl,
            color=color,
            linestyle=c.get("linestyle", "-"),
            linewidth=c.get("linewidth", 2.0),
            alpha=c.get("alpha", 1.0),
        )

    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_det_curves(
    curves: Sequence[dict[str, Any]],
    out_path: Path | str,
    *,
    title: str = "DET Curve (Normal Deviate Scale)",
    xlabel: str = "APCER / FAR (%)",
    ylabel: str = "BPCER / FRR (%)",
    clip_eps: float = 5e-4,
) -> Path:
    """Plot one or more DET curves on a normal-deviate (probit) scale."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=300)
    tick_pos = norm.ppf(_DET_TICKS_PROB)
    lo = float(norm.ppf(clip_eps))
    hi = float(norm.ppf(0.85))

    # EER diagonal (APCER == BPCER)
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#999999", linewidth=1.0, label="Đường EER (APCER = BPCER)")

    for idx, c in enumerate(curves):
        color = c.get("color", _PALETTE[idx % len(_PALETTE)])
        for sub in c.get("faint_curves", []):
            x_sub = norm.ppf(np.clip(sub["apcer"], clip_eps, 1.0 - clip_eps))
            y_sub = norm.ppf(np.clip(sub["bpcer"], clip_eps, 1.0 - clip_eps))
            ax.plot(x_sub, y_sub, color=color, alpha=0.20, linewidth=0.9)
        x_val = norm.ppf(np.clip(c["apcer"], clip_eps, 1.0 - clip_eps))
        y_val = norm.ppf(np.clip(c["bpcer"], clip_eps, 1.0 - clip_eps))
        lbl = c["label"]
        if "eer" in c and c["eer"] is not None:
            lbl = f"{lbl} (EER = {c['eer']*100:.1f}%)"
        ax.plot(
            x_val,
            y_val,
            label=lbl,
            color=color,
            linestyle=c.get("linestyle", "-"),
            linewidth=c.get("linewidth", 2.0),
            alpha=c.get("alpha", 1.0),
        )

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(_DET_TICK_LABELS, fontsize=8.5)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(_DET_TICK_LABELS, fontsize=8.5)
    ax.set_xlim(norm.ppf(0.0008), hi)
    ax.set_ylim(norm.ppf(0.0008), hi)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_crossdata_curves(crossdata_json_path: Path | str, out_dir: Path | str) -> dict[str, Path]:
    """Generate ROC, DET, and per-attack ROC figures from a crossdata_results.json file."""
    src = Path(crossdata_json_path)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    data = json.loads(src.read_text(encoding="utf-8"))
    items = data["items"]
    y_true = np.asarray([0 if r["type"] == "live" else 1 for r in items], dtype=np.int64)
    attack_types = [str(r["type"]) for r in items]
    model_names = sorted(items[0]["scores"].keys())

    arm_models: dict[str, list[str]] = defaultdict(list)
    for name in model_names:
        if "_s" in name and name.rsplit("_s", 1)[1].isdigit():
            arm_models[name.rsplit("_s", 1)[0]].append(name)
        else:
            arm_models[name].append(name)

    # Prioritize clean comparison arms if present, otherwise plot all arms
    preferred_order = ["fsl_nuaa_best", "erm_nuaa_best", "fsl_nuaa_final", "erm_nuaa_final"]
    ordered_arms = [a for a in preferred_order if a in arm_models] + [
        a for a in sorted(arm_models) if a not in preferred_order
    ]

    arm_curves: list[dict[str, Any]] = []
    arm_mean_scores: dict[str, np.ndarray] = {}
    for arm in ordered_arms:
        mnames = sorted(arm_models[arm])
        seed_mat = np.asarray([[float(r["scores"][m]) for r in items] for m in mnames], dtype=np.float64)
        mean_scores = seed_mat.mean(axis=0)
        arm_mean_scores[arm] = mean_scores
        mean_curve = compute_roc_det_curves(y_true, mean_scores, score_is_spoof=True)
        faint = [compute_roc_det_curves(y_true, row, score_is_spoof=True) for row in seed_mat] if len(mnames) > 1 else []
        arm_curves.append(
            {
                "label": f"{arm} (mean {len(mnames)} seeds)" if len(mnames) > 1 else arm,
                **mean_curve,
                "faint_curves": faint,
            }
        )

    roc_path = plot_roc_curves(
        arm_curves,
        dest / "roc_models_comparison.png",
        title="Cross-Dataset ROC Comparison (Pooled Attacks)",
    )
    det_path = plot_det_curves(
        arm_curves,
        dest / "det_models_comparison.png",
        title="Cross-Dataset DET Comparison (Pooled Attacks)",
    )

    outputs: dict[str, Path] = {"roc_models": roc_path, "det_models": det_path}

    # Per-attack-species ROC for the primary arm (exposes single-species failure per Ch. 20)
    primary_arm = ordered_arms[0]
    primary_scores = arm_mean_scores[primary_arm]
    live_idx = np.where(y_true == 0)[0]
    species_types = sorted({t for t, y in zip(attack_types, y_true.tolist()) if y == 1})
    if len(species_types) >= 2:
        species_curves: list[dict[str, Any]] = [
            {
                "label": "Pooled (all attacks)",
                **compute_roc_det_curves(y_true, primary_scores, score_is_spoof=True),
                "color": "#222222",
                "linestyle": "--",
                "linewidth": 2.2,
            }
        ]
        for atype in species_types:
            att_idx = np.asarray([i for i, (t, y) in enumerate(zip(attack_types, y_true.tolist())) if y == 1 and t == atype])
            sub_y = np.concatenate([np.zeros(len(live_idx), dtype=np.int64), np.ones(len(att_idx), dtype=np.int64)])
            sub_s = np.concatenate([primary_scores[live_idx], primary_scores[att_idx]])
            species_curves.append(
                {
                    "label": f"{atype} (n={len(att_idx)})",
                    **compute_roc_det_curves(sub_y, sub_s, score_is_spoof=True),
                }
            )
        outputs["roc_per_attack"] = plot_roc_curves(
            species_curves,
            dest / "roc_per_attack_species.png",
            title=f"Per-Attack ROC Breakdown ({primary_arm})",
        )

    return outputs
