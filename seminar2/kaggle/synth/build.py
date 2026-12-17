"""Build one Kaggle kernel folder for the end-of-term SynthASpoof campaign.

Code is bundled from a git revision (default HEAD), not from the working tree, so every
kernel of a wave runs the same committed code even while other files are being edited.
The NUAA Google Drive id is read from a local file outside the repository (the NUAA terms
forbid redistributing the link) and is only baked into the private kernel; never commit
a built folder. Stage folders go to D:/tmp/bm-fin-stage/<slug> by default.

Examples:
  python seminar2/kaggle/synth/build.py --mode probe --owner boymagic --slug bm-fin-probe --nuaa-id-file X
  python seminar2/kaggle/synth/build.py --mode boxes --owner boymagic --slug bm-fin-boxes
  python seminar2/kaggle/synth/build.py --mode train --owner boymagic --slug bm-fin-e1-fslcore-2022 \
      --run fsl_core:2022 --boxes-dataset boymagic/bm-fin-synth-boxes --nuaa-id-file X
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUNDLE_PATHS = [
    "seminar2/train_synthaspoof.py",
    "seminar2/data/synthaspoof.py",
    "seminar2/data/precompute_synthaspoof_boxes.py",
    "seminar2/eval/__init__.py",
    "seminar2/eval/metrics.py",
    "seminar2/eval/plots.py",
    "seminar2/models/__init__.py",
    "seminar2/models/fsl_core.py",
    "seminar2/models/fsl_variants.py",

]
# bundled only if present at the revision (added 2026-12-17 for the pseudo-domain proposal; older revs lack them)
OPTIONAL_BUNDLE_PATHS = [
    "seminar2/patches/ablation_switches.py",  # revisions before the lane move (TASKS.md v2)
    "seminar2/lanes/kiet/patches/ablation_switches.py",
    "seminar2/methods/__init__.py",
    "seminar2/methods/pseudo_domain.py",
    "seminar2/lanes/kiet/bonus/pseudo_domain/pseudo_domain.py",
    "seminar2/lanes/kiet/bonus/pseudo_domain/train_pd.py",
]
SYNTH_SRC = "chinguyeen/bio-data-synthaspoof-fetch"
CROSS = ["tapakah68/anti-spoofing", "trainingdatapro/anti-spoofing-live", "tapakah68/monitors-replay-attacks-dataset",
         "axondata/liveness-detection-real-and-display-attacks-5k", "axondata/3d-mannequin-dataset-for-liveness-detection"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout


def read_nuaa_id(path: str | None) -> str | None:
    if not path:
        return None
    txt = Path(path).read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"NUAA_ID\s*=\s*['\"]([^'\"]+)['\"]", txt)
    return m.group(1) if m else txt.strip()


def build(mode: str, owner: str, slug: str, *, runs: list[tuple[str, int]], rev: str = "HEAD",
          boxes_dataset: str | None = None, nuaa_id: str | None = None, par: int = 1, workers: int = 4,
          steps: int = 4000, deadline_h: float = 11.0, stage_root: Path = Path("D:/tmp/bm-fin-stage"),
          train_script: str = "seminar2/train_synthaspoof.py") -> Path:
    assert len(slug) <= 50, f"slug too long: {slug}"
    sha = git("rev-parse", rev).strip()
    bundle = {p: git("show", f"{sha}:{p}") for p in BUNDLE_PATHS}
    present = set(git("ls-tree", "-r", "--name-only", sha, "seminar2").splitlines())
    bundle.update({p: git("show", f"{sha}:{p}") for p in OPTIONAL_BUNDLE_PATHS if p in present})
    body = (Path(__file__).parent / "kernel_main.py").read_text(encoding="utf-8")
    head = (f"MODE = {mode!r}\nRUNS = {[list(r) for r in runs]!r}\nPAR = {par!r}\nWORKERS = {workers!r}\n"
            f"STEPS = {steps!r}\nDEADLINE_H = {deadline_h!r}\nNUAA_ID = {nuaa_id!r}\nREV = {sha!r}\n"
            f"TRAIN_SCRIPT = {train_script!r}\n")
    out = stage_root / slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "kernel.py").write_text(head + "BUNDLE = " + json.dumps(bundle) + "\n\n" + body, encoding="utf-8")
    datasets = list(CROSS) if mode in ("train", "probe") else []
    if mode == "train":
        assert boxes_dataset, "--boxes-dataset is required for train mode"
        # "kernel:<owner>/<slug>" = boxes from a kernel output (readable only by its owner)
        if not boxes_dataset.startswith("kernel:"):
            datasets.append(boxes_dataset)
    meta = {"id": f"{owner}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": datasets, "competition_sources": [],
            "kernel_sources": [SYNTH_SRC] + ([boxes_dataset[7:]] if (boxes_dataset or "").startswith("kernel:") else [])}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


TEST_SUITES = {
    "pytest": ["seminar2/eval/test_metrics.py", "seminar2/data/test_synthaspoof.py", "seminar2/models/test_fsl_core.py",
               "seminar2/test_train_synthaspoof.py", "seminar2/posthoc/test_posthoc.py"],
    "pytest_ablation_switches": ["seminar2/lanes/kiet/patches/test_ablation_switches.py"],
}
TEST_EXTRA = ["requirements.txt", "seminar2/results/crossdata_allseeds_20261113/crossdata_results.json",
              "seminar2/results/crossdata_allseeds_20261113/bootstrap_ci.json"]


def build_tests(owner: str, slug: str, *, rev: str = "HEAD", stage_root: Path = Path("D:/tmp/bm-fin-stage")) -> Path:
    """CPU kernel running the pytest suites on every committed .py under seminar2/ at `rev` (task K1)."""
    import base64
    import io
    import tarfile

    assert len(slug) <= 50, f"slug too long: {slug}"
    sha = git("rev-parse", rev).strip()
    files = [p for p in git("ls-tree", "-r", "--name-only", sha, "seminar2").splitlines() if p.endswith(".py")]
    files += TEST_EXTRA
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in files:
            data = subprocess.run(["git", "show", f"{sha}:{p}"], cwd=ROOT, check=True, capture_output=True).stdout
            ti = tarfile.TarInfo(p)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    b64 = base64.b64encode(buf.getvalue()).decode()
    body = (Path(__file__).parent / "tests_main.py").read_text(encoding="utf-8")
    out = stage_root / slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "kernel.py").write_text(f"REV = {sha!r}\nSUITES = {TEST_SUITES!r}\nTARB64 = {b64!r}\n\n" + body,
                                   encoding="utf-8")
    meta = {"id": f"{owner}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"tests bundle: {len(files)} files, {len(b64) / 1e6:.2f} MB base64, rev {sha[:7]}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "boxes", "train", "tests"], required=True)
    ap.add_argument("--owner", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--run", action="append", default=[], help="model:seed (repeatable)")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--boxes-dataset")
    ap.add_argument("--nuaa-id-file")
    ap.add_argument("--par", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--deadline-h", type=float, default=11.0)
    ap.add_argument("--stage-root", default="D:/tmp/bm-fin-stage")
    a = ap.parse_args()
    if a.mode == "tests":
        print("built", build_tests(a.owner, a.slug, rev=a.rev, stage_root=Path(a.stage_root)))
        return
    runs = [(r.split(":")[0], int(r.split(":")[1])) for r in a.run]
    out = build(a.mode, a.owner, a.slug, runs=runs, rev=a.rev, boxes_dataset=a.boxes_dataset,
                nuaa_id=read_nuaa_id(a.nuaa_id_file), par=a.par, workers=a.workers, steps=a.steps,
                deadline_h=a.deadline_h, stage_root=Path(a.stage_root))
    print("built", out)


if __name__ == "__main__":
    main()
