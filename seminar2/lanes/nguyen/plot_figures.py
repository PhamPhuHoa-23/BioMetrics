"""N3: Export publication-grade ROC, DET, and score-distribution figures for FSL vs ResNet-18,
broken down by presentation attack species (A4 print, cut-out print, screen replay, 3D mannequin)
across Unidata/Axon (137 items) and NUAA official test (9,123 images).

Usage:
  python seminar2/lanes/nguyen/plot_figures.py \
      --crossdata-json seminar2/results/crossdata_allseeds_20261113/crossdata_results.json \
      --crossdata-metrics seminar2/lanes/nguyen/reproduce_crossdata/crossdata_30ckpt_metrics.json \
      --nuaa-scores seminar2/lanes/nguyen/reproduce_crossdata/nuaa_plot_scores.json.gz \
      --out-dir seminar2/lanes/nguyen/figures
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.eval.plots import compute_roc_det_curves  # noqa: E402

SEEDS_6 = [2022, 2025, 2026, 2027, 2028, 2029]
SPECIES_ORDER = [
    ("live", "Người thật (live)"),
    ("print_a4", "Ảnh in A4"),
    ("print_cutout", "Ảnh in cắt rời"),
    ("replay_screen", "Phát lại màn hình"),
    ("mask_3d_mannequin", "Ma-nơ-canh 3D"),
]
SPECIES_COLORS = {
    "live": "#2a8f6f",
    "print_a4": "#1f5a99",
    "print_cutout": "#d4881c",
    "replay_screen": "#6b4c9a",
    "mask_3d_mannequin": "#c94a38",
}
DET_TICKS_PCT = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0]
DET_TICK_LABELS = ["0.2", "0.5", "1", "2", "5", "10", "20", "40", "60", "80"]


def _arm_score_matrix(items: Sequence[dict[str, Any]], prefix: str) -> np.ndarray:
    return np.asarray(
        [[float(r["scores"][f"{prefix}_s{s}"]) for r in items] for s in SEEDS_6],
        dtype=np.float64,
    )


def plot_per_attack_roc_side_by_side(
    items: Sequence[dict[str, Any]],
    out_path: Path,
) -> Path:
    y_true = np.asarray([0 if r["type"] == "live" else 1 for r in items], dtype=np.int64)
    types = [str(r["type"]) for r in items]
    live_idx = np.where(y_true == 0)[0]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.9), dpi=300, sharey=True)
    panels = [
        (axes[0], "fsl_nuaa_best", "FSL (WACV 2025, 6 seeds)"),
        (axes[1], "erm_nuaa_best", "ResNet-18 ERM (6 seeds)"),
    ]

    for ax, prefix, title in panels:
        mat = _arm_score_matrix(items, prefix)
        mean_sc = mat.mean(axis=0)

        ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", lw=1.0, label="Ngẫu nhiên (AUC = 0.500)")
        for ref_fpr, tag, y_pos in ((0.01, "FAR 1%", 0.52), (0.05, "FAR 5%", 0.34)):
            ax.axvline(ref_fpr, linestyle=":", color="#888888", lw=0.85)
            ax.text(
                ref_fpr + 0.012,
                y_pos,
                tag,
                fontsize=7.2,
                color="#444444",
                va="center",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.82),
            )

        pooled = compute_roc_det_curves(y_true, mean_sc, score_is_spoof=True)
        seed_aucs = [compute_roc_det_curves(y_true, row, score_is_spoof=True)["auc"] for row in mat]
        ax.plot(
            pooled["fpr"],
            pooled["tpr"],
            color="#222222",
            linestyle="--",
            lw=2.1,
            label=f"Gộp mọi tấn công (n=62, AUC={np.mean(seed_aucs):.3f})",
        )

        for key, label in SPECIES_ORDER[1:]:
            att_idx = np.asarray([i for i, t in enumerate(types) if t == key], dtype=np.int64)
            sub_y = np.concatenate([np.zeros(len(live_idx), dtype=np.int64), np.ones(len(att_idx), dtype=np.int64)])
            col = SPECIES_COLORS[key]
            sp_aucs = []
            for row in mat:
                sub_s = np.concatenate([row[live_idx], row[att_idx]])
                c_s = compute_roc_det_curves(sub_y, sub_s, score_is_spoof=True)
                sp_aucs.append(c_s["auc"])
                ax.plot(c_s["fpr"], c_s["tpr"], color=col, alpha=0.18, lw=0.85)
            sub_m = np.concatenate([mean_sc[live_idx], mean_sc[att_idx]])
            c_m = compute_roc_det_curves(sub_y, sub_m, score_is_spoof=True)
            ax.plot(
                c_m["fpr"],
                c_m["tpr"],
                color=col,
                lw=2.0,
                label=f"{label} (n={len(att_idx)}, AUC={np.mean(sp_aucs):.3f})",
            )

        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("APCER / FAR (Ảnh giả lọt qua)", fontsize=9.2)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=2,
            fontsize=7.6,
            frameon=True,
            framealpha=0.95,
        )

    axes[0].set_ylabel("TAR = 1 - BPCER (Người thật được chấp nhận)", fontsize=9.2)
    fig.suptitle(
        "Đường cong ROC theo từng loại tấn công trên Unidata/Axon (huấn luyện NUAA, trung bình 6 seed)",
        fontsize=11.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_det_nuaa_vs_crossdata(
    items: Sequence[dict[str, Any]],
    nuaa_plot: dict[str, Any],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), dpi=300, sharey=True)
    tick_pos = norm.ppf([p / 100.0 for p in DET_TICKS_PCT])
    clip_eps = 1e-3
    lo, hi = float(norm.ppf(clip_eps)), float(norm.ppf(0.88))

    arm_specs = [
        ("fsl_best", "fsl_nuaa_best", "FSL best (6 seeds)", "#1f5a99", "-"),
        ("erm_best", "erm_nuaa_best", "ResNet-18 best (6 seeds)", "#c94a38", "-"),
        ("fsl_final", "fsl_nuaa_final", "FSL final (6 seeds)", "#1f5a99", "--"),
        ("erm_final", "erm_nuaa_final", "ResNet-18 final (6 seeds)", "#c94a38", "--"),
    ]

    # Left panel: NUAA official test (9,123 imgs)
    ax0 = axes[0]
    ax0.plot([lo, hi], [lo, hi], linestyle=":", color="#999999", lw=1.0, label="Đường EER (APCER = BPCER)")
    ny = np.asarray(nuaa_plot["y_true"], dtype=np.int64)
    for arm_key, _, label, color, ls in arm_specs:
        arm_blob = nuaa_plot["arms"][arm_key]
        mean_sc = np.asarray(arm_blob["mean_scores"], dtype=np.float64)
        eers = []
        for s_str, row in arm_blob["per_seed"].items():
            c_s = compute_roc_det_curves(ny, np.asarray(row, dtype=np.float64), score_is_spoof=True)
            eers.append(c_s["eer"])
            ax0.plot(
                norm.ppf(np.clip(c_s["apcer"], clip_eps, 1.0 - clip_eps)),
                norm.ppf(np.clip(c_s["bpcer"], clip_eps, 1.0 - clip_eps)),
                color=color,
                linestyle=ls,
                alpha=0.16,
                lw=0.8,
            )
        c_m = compute_roc_det_curves(ny, mean_sc, score_is_spoof=True)
        ax0.plot(
            norm.ppf(np.clip(c_m["apcer"], clip_eps, 1.0 - clip_eps)),
            norm.ppf(np.clip(c_m["bpcer"], clip_eps, 1.0 - clip_eps)),
            color=color,
            linestyle=ls,
            lw=2.0,
            label=f"{label} (EER={np.mean(eers)*100:.1f}%)",
        )
    ax0.set_title("Trong miền: NUAA test chính thức (9.123 ảnh)", fontsize=10.2, fontweight="bold")

    # Right panel: Unidata/Axon cross-dataset (137 items)
    ax1 = axes[1]
    ax1.plot([lo, hi], [lo, hi], linestyle=":", color="#999999", lw=1.0, label="Đường EER (APCER = BPCER)")
    cy = np.asarray([0 if r["type"] == "live" else 1 for r in items], dtype=np.int64)
    for _, prefix, label, color, ls in arm_specs:
        mat = _arm_score_matrix(items, prefix)
        eers = []
        for row in mat:
            c_s = compute_roc_det_curves(cy, row, score_is_spoof=True)
            eers.append(c_s["eer"])
            ax1.plot(
                norm.ppf(np.clip(c_s["apcer"], clip_eps, 1.0 - clip_eps)),
                norm.ppf(np.clip(c_s["bpcer"], clip_eps, 1.0 - clip_eps)),
                color=color,
                linestyle=ls,
                alpha=0.16,
                lw=0.8,
            )
        c_m = compute_roc_det_curves(cy, mat.mean(axis=0), score_is_spoof=True)
        ax1.plot(
            norm.ppf(np.clip(c_m["apcer"], clip_eps, 1.0 - clip_eps)),
            norm.ppf(np.clip(c_m["bpcer"], clip_eps, 1.0 - clip_eps)),
            color=color,
            linestyle=ls,
            lw=2.0,
            label=f"{label} (EER={np.mean(eers)*100:.1f}%)",
        )
    ax1.set_title("Chéo miền: Unidata/Axon (137 mẫu, 4 loại giả)", fontsize=10.2, fontweight="bold")

    for ax in axes:
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(DET_TICK_LABELS, fontsize=8.2)
        ax.set_yticks(tick_pos)
        ax.set_yticklabels(DET_TICK_LABELS, fontsize=8.2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("APCER / FAR (%)", fontsize=9.2)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)
    axes[0].set_ylabel("BPCER / FRR (%)", fontsize=9.2)

    fig.suptitle(
        "Đường cong DET (thang chuẩn probit): Trong miền NUAA so với chéo miền Unidata/Axon",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_score_distribution_crossdata(
    items: Sequence[dict[str, Any]],
    cd_metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 6.8), dpi=300, sharex=True)
    panels = [
        (axes[0], "fsl_nuaa_best", "fsl_best", "FSL (WACV 2025, best, trung bình 6 seed)"),
        (axes[1], "erm_nuaa_best", "erm_best", "ResNet-18 ERM (best, trung bình 6 seed)"),
    ]

    for ax, prefix, arm_key, title in panels:
        mat = _arm_score_matrix(items, prefix)
        mean_sc = mat.mean(axis=0)
        arm_info = cd_metrics["arms_summary"][arm_key]
        thr_tr = arm_info["at_nuaa_train_eer"]["threshold"]["mean"]

        ax.axvline(0.5, color="#333333", linestyle="--", lw=1.3, label="Ngưỡng cố định 0.50")
        ax.axvline(thr_tr, color="#c94a38", linestyle=":", lw=1.5, label=f"Ngưỡng EER NUAA train TB ({thr_tr:.3f})")

        y_positions = list(range(len(SPECIES_ORDER)))[::-1]
        y_labels = []
        for ypos, (key, label) in zip(y_positions, SPECIES_ORDER):
            idxs = [i for i, r in enumerate(items) if r["type"] == key]
            vals = mean_sc[idxs]
            col = SPECIES_COLORS[key]
            # Box summary (median + IQR)
            ax.boxplot(
                [vals],
                positions=[ypos],
                vert=False,
                widths=0.38,
                patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor=col, alpha=0.22, edgecolor=col, lw=1.2),
                medianprops=dict(color=col, lw=2.0),
                whiskerprops=dict(color=col, lw=1.1),
                capprops=dict(color=col, lw=1.1),
            )
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(vals, np.full_like(vals, ypos, dtype=np.float64) + jitter, color=col, alpha=0.72, s=18, edgecolors="none")

            if key == "live":
                bp = arm_info["at_0.5"]["bpcer"]["mean"] * 100.0
                stat_txt = f"BPCER@0.5={bp:.1f}%"
            else:
                ap = arm_info["at_0.5"]["per_attack_apcer"][key]["mean"] * 100.0
                auc_v = arm_info["per_attack_auc"][key]["mean"]
                stat_txt = f"AUC={auc_v:.3f} | APCER@0.5={ap:.0f}%"
            ax.text(1.02, ypos, stat_txt, va="center", ha="left", fontsize=8.0, color="#222222")
            y_labels.append(f"{label}\n(n={len(idxs)})")

        ax.set_yticks(y_positions)
        ax.set_yticklabels(y_labels, fontsize=8.4)
        ax.set_xlim(-0.03, 1.38)
        ax.set_xticks([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
        ax.set_title(title, fontsize=10.2, fontweight="bold", loc="left")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", bbox_to_anchor=(0.74, 0.02), fontsize=7.8, frameon=True, framealpha=0.92)

    axes[1].set_xlabel("Xác suất giả mạo p(spoof) trung bình 6 seed (0 = thật, 1 = giả)", fontsize=9.5)
    fig.suptitle(
        "Phân bố điểm chéo miền Unidata/Axon tách theo từng loại tấn công (huấn luyện NUAA)",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_score_distribution_nuaa(
    nuaa_plot: dict[str, Any],
    out_path: Path,
) -> Path:
    ny = np.asarray(nuaa_plot["y_true"], dtype=np.int64)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300, sharey=True)
    bins = np.linspace(0.0, 1.0, 41)

    for ax, arm_key, title in (
        (axes[0], "fsl_best", "FSL best trên NUAA test (trung bình 6 seed)"),
        (axes[1], "erm_best", "ResNet-18 ERM best trên NUAA test (trung bình 6 seed)"),
    ):
        arm_blob = nuaa_plot["arms"][arm_key]
        sc = np.asarray(arm_blob["mean_scores"], dtype=np.float64)
        thr_tr = float(arm_blob["mean_train_thr"])
        live_sc = sc[ny == 0]
        spoof_sc = sc[ny == 1]

        ax.hist(live_sc, bins=bins, density=True, alpha=0.58, color="#2a8f6f", label=f"Người thật (n={len(live_sc)})")
        ax.hist(spoof_sc, bins=bins, density=True, alpha=0.55, color="#c94a38", label=f"Ảnh in giả (n={len(spoof_sc)})")
        ax.axvline(0.5, color="#333333", linestyle="--", lw=1.3, label="Ngưỡng 0.50")
        ax.axvline(thr_tr, color="#1f5a99", linestyle=":", lw=1.6, label=f"EER train TB ({thr_tr:.3f})")
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Xác suất giả mạo p(spoof)", fontsize=9.2)
        ax.set_xlim(-0.02, 1.02)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper center", fontsize=7.8, frameon=True, framealpha=0.92)

    axes[0].set_ylabel("Mật độ phân bố", fontsize=9.2)
    fig.suptitle(
        "Phân bố điểm trong miền trên NUAA test chính thức (9.123 ảnh, 30 checkpoint)",
        fontsize=10.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="N3: Generate ROC, DET, and score distribution plots.")
    ap.add_argument(
        "--crossdata-json",
        type=Path,
        default=REPO_ROOT / "seminar2" / "results" / "crossdata_allseeds_20261113" / "crossdata_results.json",
    )
    ap.add_argument(
        "--crossdata-metrics",
        type=Path,
        default=REPO_ROOT / "seminar2" / "lanes" / "nguyen" / "reproduce_crossdata" / "crossdata_30ckpt_metrics.json",
    )
    ap.add_argument(
        "--nuaa-scores",
        type=Path,
        default=REPO_ROOT / "seminar2" / "lanes" / "nguyen" / "reproduce_crossdata" / "nuaa_plot_scores.json.gz",
    )
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "seminar2" / "lanes" / "nguyen" / "figures")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cd_raw = json.loads(args.crossdata_json.read_text(encoding="utf-8"))
    cd_metrics = json.loads(args.crossdata_metrics.read_text(encoding="utf-8"))
    nuaa_plot = json.loads(gzip.open(args.nuaa_scores, "rt", encoding="utf-8").read())

    outs = [
        plot_per_attack_roc_side_by_side(cd_raw["items"], args.out_dir / "roc_per_attack_fsl_vs_erm.png"),
        plot_det_nuaa_vs_crossdata(cd_raw["items"], nuaa_plot, args.out_dir / "det_nuaa_vs_crossdata.png"),
        plot_score_distribution_crossdata(cd_raw["items"], cd_metrics, args.out_dir / "score_distribution_crossdata.png"),
        plot_score_distribution_nuaa(nuaa_plot, args.out_dir / "score_distribution_nuaa.png"),
    ]
    for p in outs:
        print(f"[N3] Saved {p} ({p.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
