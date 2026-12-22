"""ROC and DET for SynthASpoof-trained models: ResNet-18 and FSL (E1) and FSL with SIM per image (H3), 3 seeds each.

Writes final/report/figures/roc_synth.png and det_synth.png. Left panel SynthASpoof test, right panel Unidata/Axon.
Spoof is the positive class (label 1, higher score = more spoof-like), as in train_synthaspoof.py.

  python seminar2/lanes/minh/plot_synth_curves.py
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import det_curve, roc_curve  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "final" / "report" / "figures"
SEEDS = (2022, 2023, 2024)
SCORE_KEY = "scores"
MODELS = {
    "ResNet-18": (lambda s: HERE / "e1" / f"s{s}" / f"erm_s{s}", "#4C72B0"),
    "FSL": (lambda s: HERE / "e1" / f"s{s}" / f"fsl_official_s{s}", "#C44E52"),
    "FSL, SIM per image": (lambda s: HERE / "h3" / f"fsl_simps_s{s}", "#55A868"),
}
SPLITS = (("final", "SynthASpoof test"), ("crossdata_unidata_axon", "Unidata, Axon (cross-dataset)"))


def load(d: Path, split: str):
    p = json.loads(gzip.open(d / "predictions.json.gz").read())
    if split == "final":
        t = p["final"]["test"]
        return np.asarray(t["y"]), np.asarray(t[SCORE_KEY])
    p = p[split]
    y = np.array([0 if x["type"] == "live" else 1 for x in p])
    s = np.array([x["scores"]["final"] for x in p])
    return y, s


def main() -> None:
    plt.rcParams.update({"font.size": 9})
    fig_r, ax_r = plt.subplots(1, 2, figsize=(7.2, 3.2))
    fig_d, ax_d = plt.subplots(1, 2, figsize=(7.2, 3.2))
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95]
    for j, (split, title) in enumerate(SPLITS):
        for name, (path, color) in MODELS.items():
            for k, s in enumerate(SEEDS):
                y, sc = load(path(s), split)
                fpr, tpr, _ = roc_curve(y, sc)
                ax_r[j].plot(fpr, tpr, color=color, lw=1.1, alpha=0.85, label=name if k == 0 else None)
                fp, fn, _ = det_curve(y, sc)
                eps = 1e-4
                ax_d[j].plot(norm.ppf(np.clip(fp, eps, 1 - eps)), norm.ppf(np.clip(fn, eps, 1 - eps)),
                             color=color, lw=1.1, alpha=0.85, label=name if k == 0 else None)
        a = ax_r[j]
        a.plot([0, 1], [0, 1], ls=":", color="grey", lw=0.8)
        a.set_title(title)
        a.set_xlabel("BPCER (bona fide flagged as attack)")
        a.set_ylabel("1 - APCER (attacks detected)")
        if split == "final":
            a.set_xscale("log")
            a.set_xlim(1e-4, 1)
            a.set_ylim(0.6, 1.01)
        a.grid(alpha=0.3)
        d = ax_d[j]
        d.plot(norm.ppf([0.001, 0.999]), norm.ppf([0.999, 0.001]), ls=":", color="grey", lw=0.8)
        d.set_xticks(norm.ppf(ticks))
        d.set_xticklabels([f"{t:g}" for t in ticks], rotation=45)
        d.set_yticks(norm.ppf(ticks))
        d.set_yticklabels([f"{t:g}" for t in ticks])
        d.set_xlim(norm.ppf(0.0005), norm.ppf(0.98))
        d.set_ylim(norm.ppf(0.0005), norm.ppf(0.98))
        d.set_title(title)
        d.set_xlabel("BPCER")
        d.set_ylabel("APCER")
        d.grid(alpha=0.3)
    ax_r[1].legend(loc="lower right", fontsize=8, frameon=False)
    ax_d[1].legend(loc="lower left", fontsize=8, frameon=False)
    for f, name in ((fig_r, "roc_synth.png"), (fig_d, "det_synth.png")):
        f.tight_layout()
        f.savefig(OUT / name, dpi=200)
    print("wrote", OUT / "roc_synth.png", OUT / "det_synth.png")


if __name__ == "__main__":
    main()
