"""Build one private Kaggle T4 kernel (does not push).  python build_kernel.py {smoke|diag|arms} [--dfi energy|amplitude]

Needs the private dataset <owner>/bm-quy-boxes and the kernel output <owner>/bm-synthaspoof-fetch. The NUAA Drive id is read
from the gitignored file and exists only in the built private kernel; the stage folder is outside the repository.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STAGE = Path.home() / "working_space/.work/biometrics"
FILES = ["seminar2/train_synthaspoof.py", "seminar2/data/synthaspoof.py", "seminar2/eval/__init__.py", "seminar2/eval/metrics.py",
         "seminar2/eval/plots.py", "seminar2/models/__init__.py", "seminar2/models/fsl_core.py", "seminar2/models/fsl_variants.py",
         "seminar2/lanes/kiet/patches/ablation_switches.py", "seminar2/lanes/minh/patches/sim_per_sample.py",
         "seminar2/lanes/minh/patches/spectral_block.py",
         *[f"seminar2/lanes/quy/capture/{f}" for f in ("bands.py", "train_capture.py", "diag.py", "test_bands.py", "verdict.py", "PREREG.md")]]
CROSS = ["tapakah68/anti-spoofing", "trainingdatapro/anti-spoofing-live", "tapakah68/monitors-replay-attacks-dataset",
         "axondata/liveness-detection-real-and-display-attacks-5k", "axondata/3d-mannequin-dataset-for-liveness-detection"]
SEEDS = (2022, 2023, 2024)

ap = argparse.ArgumentParser()
ap.add_argument("task", choices=["smoke", "diag", "arms"])
ap.add_argument("--dfi", choices=["energy", "amplitude"])
ap.add_argument("--owner", default="nguyenlamphuquy")
a = ap.parse_args()

base = [["fsl_official", "fsl_official", ""], ["erm", "erm", ""]]
arms = lambda m: [["fsl_dfi", "fsl_official", f"--dfi {m}"], ["erm_dfi", "erm", f"--dfi {m}"],
                  ["fsl_codec", "fsl_official", "--codec-aug 0.5"], ["erm_codec", "erm", "--codec-aug 0.5"],
                  ["erm_reallive", "erm", "--real-live 0.25 @NUAA"]]
if a.task == "arms" and not a.dfi:
    ap.error("arms needs --dfi, chosen by verdict.py")
cfg = {"smoke": base + arms("energy") + [["fsl_dfiamp", "fsl_official", "--dfi amplitude"]], "diag": base, "arms": a.dfi and arms(a.dfi)}[a.task]
seeds = SEEDS[:1] if a.task == "smoke" else SEEDS
runs = [[t, m, s, f] for s in seeds for t, m, f in cfg]
steps, extra, dargs, dl = 4000, "", "", 11
if a.task == "smoke":
    steps, dl = 40, 1.5
    extra = "--val-every 40 --log-every 10 --max-dev-samples 200 --max-test-samples 200 --crossdata-limit 16"
    dargs = "--n-per-group 40 --planted-steps 60 --crossdata-limit 40"

bundle = {f: (ROOT / f).read_text() for f in FILES}
sha = {f: hashlib.sha256(t.encode()).hexdigest()[:16] for f, t in bundle.items()}
boxes = ROOT / "seminar2/lanes/minh/data/synthaspoof_mtcnn_boxes.json.gz"
consts = {"RUNS": runs, "STEPS": steps, "EXTRA": extra, "DIAG_ARGS": dargs, "DEADLINE_H": dl, "SHA256": sha,
          "NUAA_ID": (ROOT / "seminar2/data/.nuaa_drive_id").read_text().strip(),
          "BOXES_SHA256": hashlib.sha256(gzip.open(boxes, "rb").read()).hexdigest()}
slug = f"bm-quy-cap-{a.task}"
out = STAGE / f"stage_cap_{a.task}"
out.mkdir(parents=True, exist_ok=True)
(out / "kernel.py").write_text("".join(f"{k} = {v!r}\n" for k, v in consts.items()) + "BUNDLE = " + json.dumps(bundle) + "\n" + (HERE / "kernel_main.py").read_text())
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{a.owner}/{slug}", "title": slug, "code_file": "kernel.py", "language": "python", "kernel_type": "script", "is_private": True,
    "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": CROSS + [f"{a.owner}/bm-quy-boxes"],
    "competition_sources": [], "kernel_sources": [f"{a.owner}/bm-synthaspoof-fetch"]}, indent=1))
print(out, len(runs), "runs", round((out / "kernel.py").stat().st_size / 1e6, 2), "MB")
