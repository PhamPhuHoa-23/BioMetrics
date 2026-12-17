"""End-to-end reproducibility smoke test on CPU, no licensed data, fixed seeds (rubric C1/C3).

What it runs (the SAME code path as the real SynthASpoof experiment):
  1. writes a small procedural face dataset as a ZIP with the exact SynthASpoof folder layout
     (BonaFide / PAs/{Webcam,Samsung,iPad}_ReplayAttack / PAs/PrintAttack), drawn with the
     face/moire generator ideas of seminar2/data/make_synthetic_ocim.py;
  2. calls seminar2/train_synthaspoof.py::train_and_evaluate for `fsl_core` (our FSL
     implementation) and `erm` (ResNet-18 baseline): identity-disjoint 70/15/15 split,
     dev-EER threshold, final + best_dev checkpoints, per-image predictions;
  3. re-scores the saved test predictions with seminar2/eval/metrics.py (AUC, HTER at the dev
     threshold, TAR@FAR, BPCER@APCER = BPCER20/BPCER100, ISO worst-case APCER) and draws a
     two-model ROC and DET with seminar2/eval/plots.py;
  4. writes everything under --out (default tmp/smoke_e2e/, which gets its own `.gitignore`).

The numbers it prints are a PIPELINE CHECK on toy data with randomly initialised networks and
a few dozen steps. They are not a reproduction result and must not be quoted as one.

  python seminar2/repro/run_smoke_e2e.py                    # ~ a few minutes on a laptop CPU
  python seminar2/repro/run_smoke_e2e.py --image-size 256 --steps 30   # paper input size, ~2-3x slower
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# --------------------------------------------------------------------------------------
# 1. Procedural SynthASpoof-layout data (ideas from seminar2/data/make_synthetic_ocim.py)
# --------------------------------------------------------------------------------------
SPECIES_DIRS = {
    "bonafide": "SynthASpoof/BonaFide",
    "replay_webcam": "SynthASpoof/PAs/Webcam_ReplayAttack",
    "replay_samsung": "SynthASpoof/PAs/Samsung_ReplayAttack",
    "replay_ipad": "SynthASpoof/PAs/iPad_ReplayAttack",
    "print": "SynthASpoof/PAs/PrintAttack",
}
REPLAY_MOIRE = {"replay_webcam": (3.0, 20.0), "replay_samsung": (4.5, 70.0), "replay_ipad": (6.0, 120.0)}


def _face(rng: np.random.Generator, size: int, ident: dict) -> np.ndarray:
    img = np.full((size, size, 3), ident["bg"], np.float32)
    c = (size // 2 + int(rng.integers(-4, 5)), size // 2 + int(rng.integers(-4, 5)))
    axes = (int(size * ident["ax"][0]), int(size * ident["ax"][1]))
    cv2.ellipse(img, c, axes, 0, 0, 360, ident["skin"], -1)
    for dx in (-1, 1):
        cv2.circle(img, (int(c[0] + dx * axes[0] * 0.4), int(c[1] - axes[1] * 0.2)), max(2, size // 28), (40, 40, 40), -1)
    cv2.ellipse(img, (c[0], int(c[1] + axes[1] * 0.45)), (max(2, axes[0] // 3), max(1, size // 40)), 0, 0, 360, (60, 60, 140), -1)
    img += rng.normal(0, 6, img.shape)
    return cv2.GaussianBlur(img, (5, 5), 1.2)


def _moire(size: int, period: float, angle: float, phase: float) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    t = np.deg2rad(angle)
    return np.sin(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / period + phase)


def render(rng: np.random.Generator, species: str, ident: dict, size: int) -> np.ndarray:
    img = _face(rng, size, ident)
    if rng.random() < 0.3:  # faint texture on some bona fide images too: task is not trivially separable
        img += 3.0 * _moire(size, rng.uniform(2.5, 9.0), rng.uniform(0, 180), rng.uniform(0, 6.28))[..., None]
    if species in REPLAY_MOIRE:
        period, angle = REPLAY_MOIRE[species]
        img = 0.85 * img + 0.15 * img.mean() + 10.0  # screen glow, lower contrast
        img += 4.0 * _moire(size, period * rng.uniform(0.9, 1.1), angle + rng.uniform(-8, 8), rng.uniform(0, 6.28))[..., None]
    elif species == "print":
        img = 0.7 * img + 0.3 * img.mean()  # paper: low contrast
        img = cv2.GaussianBlur(img, (0, 0), 1.6)
        img *= np.array([0.95, 1.0, 1.08], np.float32)  # ink colour cast (BGR)
    return np.clip(img, 0, 255).astype(np.uint8)


def write_synthetic_zip(path: Path, n_ids: int, size: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    counts = {k: 0 for k in SPECIES_DIRS}
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for i in range(n_ids):
            ident = {
                "bg": rng.uniform(40, 120, 3).tolist(),
                "skin": rng.uniform([120, 140, 170], [170, 185, 220]).tolist(),
                "ax": (rng.uniform(0.26, 0.32), rng.uniform(0.34, 0.40)),
            }
            stem = f"img{i:06d}.png"
            species_list = ["bonafide", "replay_webcam", "replay_samsung", "replay_ipad"]
            if i % 3 == 0:  # PrintAttack is the minority class, as in the real SynthASpoof
                species_list.append("print")
            for sp in species_list:
                ok, buf = cv2.imencode(".png", render(rng, sp, ident, size))
                assert ok
                zf.writestr(f"{SPECIES_DIRS[sp]}/{stem}", buf.tobytes())
                counts[sp] += 1
    return counts


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _env() -> dict:
    import torch

    out = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
           "cpu_threads": torch.get_num_threads()}
    for mod in ("torchvision", "numpy", "albumentations", "cv2", "matplotlib"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "missing"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "tmp" / "smoke_e2e")
    ap.add_argument("--models", nargs="+", default=["fsl_core", "erm"])
    ap.add_argument("--ids", type=int, default=40, help="synthetic identities (x4-5 images each)")
    ap.add_argument("--data-size", type=int, default=128, help="stored image size (px)")
    ap.add_argument("--image-size", type=int, default=128, help="network input size (paper: 256; 128 keeps the CPU smoke short)")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--data-seed", type=int, default=2026)
    a = ap.parse_args(argv)

    t_all = time.perf_counter()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("# smoke outputs: never commit\n*\n", encoding="utf-8")

    from seminar2.data.synthaspoof import index_synthaspoof_zip
    from seminar2.eval.metrics import evaluate_predictions
    from seminar2.eval.plots import compute_roc_det_curves, plot_det_curves, plot_roc_curves
    from seminar2.train_synthaspoof import build_argparser, train_and_evaluate

    # 1. data
    t0 = time.perf_counter()
    zp = out / "data" / "SynthASpoof.zip"
    counts = write_synthetic_zip(zp, a.ids, a.data_size, a.data_seed)
    records, zmeta = index_synthaspoof_zip(zp)
    t_data = time.perf_counter() - t0
    print(f"[data] {zmeta['n_records']} images, {zmeta['n_unique_identities']} identities, {counts} ({t_data:.1f}s)", flush=True)

    # 2. train + evaluate through train_synthaspoof.py
    runs = {}
    for m in a.models:
        t0 = time.perf_counter()
        run_dir = out / f"{m}_s{a.seed}"
        args = build_argparser().parse_args([
            "--model", m, "--zip", str(zp), "--out-dir", str(run_dir),
            "--steps", str(a.steps), "--val-every", str(max(1, a.steps // 2)), "--log-every", str(max(1, a.steps // 5)),
            "--batch-size", str(a.batch_size), "--eval-batch-size", "32", "--max-dev-samples", "400",
            "--image-size", str(a.image_size), "--workers", "0", "--device", "cpu", "--seed", str(a.seed),
        ])
        summary = train_and_evaluate(args)
        runs[m] = {"dir": run_dir, "summary": summary, "seconds": round(time.perf_counter() - t0, 1)}
        print(f"[train] {m}: {runs[m]['seconds']}s, train/dev/test images = "
              f"{summary['train_images']}/{summary['dev_images']}/{summary['test_images']}", flush=True)

    # 3. re-score saved predictions with metrics.py and plot both models together
    curves, table = [], {}
    for m, r in runs.items():
        preds = json.loads(gzip.open(r["dir"] / "predictions.json.gz", "rt", encoding="utf-8").read())
        thr = r["summary"]["checkpoints"]["final"]["dev_eer_threshold"]
        test = preds["final"]["test"]
        rep = evaluate_predictions(test["y"], test["scores"], threshold=thr, threshold_source="dev_eer_final",
                                   attack_types=test["species"], score_is_spoof=True)
        # metrics.py on the saved scores must reproduce what train_synthaspoof.py stored
        stored = r["summary"]["checkpoints"]["final"]["test_report"]
        assert abs(stored["auc"] - rep["auc"]) < 1e-12 and abs(stored["hter"] - rep["hter"]) < 1e-12
        table[m] = {
            "n_test": rep["n_total"],
            "auc": round(rep["auc"], 4),
            "hter_at_dev_thr": round(rep["hter"], 4),
            "dev_eer_threshold": round(thr, 6),
            "tar_at_far_5pct": round(rep["tpr_at_fpr_5pct"], 4),
            "bpcer_at_apcer_5pct (BPCER20)": round(rep["bpcer_at_apcer_5pct"], 4),
            "bpcer_at_apcer_1pct (BPCER100)": round(rep["bpcer_at_apcer_1pct"], 4),
            "worst_case_apcer": round(rep["iso_30107_3"]["worst_case_apcer"], 4),
            "worst_attack_types": rep["iso_30107_3"]["worst_attack_types"],
            "train_seconds": r["summary"]["train_seconds"],
            "sec_per_step": r["summary"]["sec_per_step"],
            "params_m": r["summary"]["cost"]["params_m"],
            "gflops": r["summary"]["cost"]["gflops"],
        }
        curves.append({"label": f"{m} (seed {a.seed}, final)", **compute_roc_det_curves(test["y"], test["scores"])})
    roc = plot_roc_curves(curves, out / "roc_smoke.png", title="Smoke test ROC (synthetic toy data, NOT a result)")
    det = plot_det_curves(curves, out / "det_smoke.png", title="Smoke test DET (synthetic toy data, NOT a result)")

    total = round(time.perf_counter() - t_all, 1)
    report = {
        "note": "pipeline check on procedural toy data, random init, few steps: NOT a reproduction result",
        "git_head": _git_head(),
        "env": _env(),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "data": {"zip": str(zp), "n_images": zmeta["n_records"], "n_identities": zmeta["n_unique_identities"],
                 "species_counts": zmeta["species_counts"], "seconds": round(t_data, 1)},
        "models": table,
        "artifacts": {"roc": str(roc), "det": str(det), **{f"{m}_run_dir": str(r["dir"]) for m, r in runs.items()}},
        "total_seconds": total,
    }
    (out / "smoke_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\nmodel        AUC     HTER@dev  BPCER20  BPCER100  worstAPCER  s/step")
    for m, t in table.items():
        print(f"{m:<10} {t['auc']:>6.3f} {t['hter_at_dev_thr']*100:>8.1f}% {t['bpcer_at_apcer_5pct (BPCER20)']*100:>7.1f}% "
              f"{t['bpcer_at_apcer_1pct (BPCER100)']*100:>8.1f}% {t['worst_case_apcer']*100:>9.1f}%  {t['sec_per_step']:.3f}")
    print(f"\nwrote {out / 'smoke_summary.json'}, {roc.name}, {det.name}  (total {total}s)")
    print("Toy data + random init + few steps: these numbers check the pipeline only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
