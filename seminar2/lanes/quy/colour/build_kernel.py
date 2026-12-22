"""Build the private Kaggle T4 kernel for probe.py (does not push). Reuses the setup half of ../capture/kernel_main.py."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, CAP = HERE.parents[3], HERE.parent / "capture"
OUT = Path.home() / "working_space/.work/biometrics/stage_colour"
FILES = ["seminar2/train_synthaspoof.py", "seminar2/data/synthaspoof.py", "seminar2/eval/__init__.py", "seminar2/eval/metrics.py",
         "seminar2/eval/plots.py", "seminar2/models/__init__.py", "seminar2/models/fsl_core.py", "seminar2/models/fsl_variants.py",
         "seminar2/lanes/kiet/patches/ablation_switches.py", "seminar2/lanes/minh/patches/sim_per_sample.py",
         "seminar2/lanes/minh/patches/spectral_block.py",
         *[f"seminar2/lanes/quy/capture/{f}" for f in ("bands.py", "framecache.py", "train_capture.py", "diag.py", "test_bands.py")],
         *[f"seminar2/lanes/quy/colour/{f}" for f in ("probe.py", "verdict.py", "PREREG.md")]]
TAIL = '''
P = f"{REPO}/seminar2/lanes/quy/colour"
for name, extra in (("selftest", None), ("smoke", "--limit 16"), ("full", "")):
    cmd = f"{sys.executable} {P}/probe.py" + ("" if extra is None else f" {COMMON} --ckpt-root /kaggle/input --out {W}/{name} {extra}")
    with open(f"{W}/{name}.log", "w") as fh:
        rc = subprocess.run(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, env=ENV).returncode
    tail = open(f"{W}/{name}.log").read()[-3000:]
    S["results"].append({"name": name, "rc": rc})
    save()
    log(f"{name} rc={rc}\\n{tail}")
    if rc:
        sys.exit(f"{name} failed")
S["done"] = True
save()
'''
bundle = {f: (ROOT / f).read_text() for f in FILES}
boxes = ROOT / "seminar2/lanes/minh/data/synthaspoof_mtcnn_boxes.json.gz"
consts = {"RUNS": [], "STEPS": 0, "EXTRA": "", "DIAG_ARGS": "", "DEADLINE_H": 3,
          "SHA256": {f: hashlib.sha256(t.encode()).hexdigest()[:16] for f, t in bundle.items()},
          "NUAA_ID": (ROOT / "seminar2/data/.nuaa_drive_id").read_text().strip(),
          "BOXES_SHA256": hashlib.sha256(gzip.open(boxes, "rb").read()).hexdigest()}
setup = (CAP / "kernel_main.py").read_text().split("queue, active, free")[0]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "kernel.py").write_text("".join(f"{k} = {v!r}\n" for k, v in consts.items()) + "BUNDLE = " + json.dumps(bundle) + "\n" + setup + TAIL)
me = "nguyenlamphuquy"
(OUT / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{me}/bm-quy-colour", "title": "bm-quy-colour", "code_file": "kernel.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": ["tapakah68/anti-spoofing", "trainingdatapro/anti-spoofing-live", "tapakah68/monitors-replay-attacks-dataset",
                        "axondata/liveness-detection-real-and-display-attacks-5k", "axondata/3d-mannequin-dataset-for-liveness-detection",
                        f"{me}/bm-quy-boxes", f"{me}/bm-quy-ckpt"],
    "competition_sources": [], "kernel_sources": [f"{me}/bm-synthaspoof-fetch"]}, indent=1))
compile((OUT / "kernel.py").read_text(), "kernel.py", "exec")
print(OUT)
