"""Build one Kaggle kernel folder for lane Minh (smoke M2 and E1 M3). Does not push.

Code comes from a git revision (default HEAD), the MTCNN box file (lane Minh data/, 1.5 MB, too big to embed: Kaggle
rejects kernel sources over about 1 MB) is a private dataset <owner>/bm-minh-boxes that must exist on the
pushing account (upload_boxes.py). Push with kaggle_pool.py run <owner> (see RUN.md). The NUAA Drive id is read from a local gitignored
file and baked only into the private kernel; never commit a built folder.

  python3 seminar2/lanes/minh/build_kernel.py --slug bm-minh-smoke --run fsl_official:2022 --run erm:2022 \
      --steps 200 --extra "--log-every 20 --val-every 200" --stage-root $TMPDIR/minh-stage
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUNDLE_PATHS = [
    "seminar2/train_synthaspoof.py",
    "seminar2/data/synthaspoof.py",
    "seminar2/eval/__init__.py",
    "seminar2/eval/metrics.py",
    "seminar2/eval/plots.py",
    "seminar2/models/__init__.py",
    "seminar2/models/fsl_core.py",
    "seminar2/models/fsl_variants.py",
    "seminar2/lanes/kiet/patches/ablation_switches.py",
    "seminar2/lanes/minh/patches/sim_per_sample.py",
    "seminar2/lanes/minh/patches/spectral_block.py",
    "seminar2/lanes/minh/audit_h2q3.py",
    "seminar2/lanes/minh/compression_probe.py",
]
SYNTH_SRC = "chinguyeen/bio-data-synthaspoof-fetch"
CROSS = ["tapakah68/anti-spoofing", "trainingdatapro/anti-spoofing-live", "tapakah68/monitors-replay-attacks-dataset",
         "axondata/liveness-detection-real-and-display-attacks-5k", "axondata/3d-mannequin-dataset-for-liveness-detection"]
BOXES = HERE / "data" / "synthaspoof_mtcnn_boxes.json.gz"
BOXES_SLUG = "bm-minh-boxes"
NUAA_ID_FILE = ROOT / "seminar2" / "data" / ".nuaa_drive_id"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout


def nuaa_id() -> str | None:
    if not NUAA_ID_FILE.exists():
        return None
    txt = NUAA_ID_FILE.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"NUAA_ID\s*=\s*['\"]([^'\"]+)['\"]", txt)
    return m.group(1) if m else txt.strip()


def build(slug: str, runs: list[tuple], *, rev: str, steps: int, workers: int, deadline_h: float,
          extra: str, stage_root: Path, owner: str = "minh2duy", no_nuaa: bool = False, synth_src: str = SYNTH_SRC, audit_ckpt: str | None = None, probe: bool = False) -> Path:
    assert len(slug) <= 50, slug
    sha = git("rev-parse", rev).strip()
    bundle = {p: git("show", f"{sha}:{p}") for p in BUNDLE_PATHS}
    body = (HERE / "kernel_main.py").read_text(encoding="utf-8")
    head = (f"RUNS = {[list(r) for r in runs]!r}\nSTEPS = {steps!r}\nWORKERS = {workers!r}\nDEADLINE_H = {deadline_h!r}\n"
            f"NUAA_ID = {(None if no_nuaa else nuaa_id())!r}\nREV = {sha!r}\nEXTRA = {extra!r}\n"
            f"AUDIT = {audit_ckpt is not None!r}\nPROBE = {probe!r}\n"
            f"BOXES_SHA256 = {hashlib.sha256(gzip.open(BOXES, 'rb').read()).hexdigest()!r}\n"
            "")
    out = stage_root / slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "kernel.py").write_text(head + "BUNDLE = " + json.dumps(bundle) + "\n\n" + body, encoding="utf-8")
    meta = {"id": f"{owner}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": not probe, "enable_internet": True,
            **({} if probe else {"machine_shape": "NvidiaTeslaT4"}), "dataset_sources": list(CROSS) + [f"{owner}/{BOXES_SLUG}"] + ([audit_ckpt] if audit_ckpt else []), "competition_sources": [],
            "kernel_sources": [synth_src]}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--run", action="append", required=False, default=[], help="model:seed (repeatable)")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--deadline-h", type=float, default=11.0)
    ap.add_argument("--extra", default="")
    ap.add_argument("--stage-root", type=Path, required=True)
    ap.add_argument("--owner", required=True, help="Kaggle account that will push (holds the boxes dataset)")
    ap.add_argument("--no-nuaa", action="store_true")
    ap.add_argument("--audit-ckpt", default=None, help="dataset slug with *_final_s2022.pt; switches the kernel to H2/Q3 audit mode")
    ap.add_argument("--probe", action="store_true", help="CPU kernel running compression_probe.py (C1); needs --audit-ckpt")
    ap.add_argument("--synth-src", default=SYNTH_SRC, help="kernel whose output holds SynthASpoof.zip")
    a = ap.parse_args()
    runs = []
    for r in a.run:
        p = r.split(":", 3)  # model:seed[:tag[:extra flags]]
        runs.append((p[0], int(p[1])) + tuple(p[2:]) if len(p) > 2 else (p[0], int(p[1])))
    out = build(a.slug, runs, rev=a.rev, steps=a.steps, workers=a.workers, deadline_h=a.deadline_h, extra=a.extra,
                stage_root=a.stage_root, owner=a.owner, no_nuaa=a.no_nuaa, synth_src=a.synth_src, audit_ckpt=a.audit_ckpt, probe=a.probe)
    size = (out / "kernel.py").stat().st_size / 1e6
    print(f"built {out} (kernel.py {size:.2f} MB, rev {git('rev-parse', a.rev).strip()[:7]})")


if __name__ == "__main__":
    main()
