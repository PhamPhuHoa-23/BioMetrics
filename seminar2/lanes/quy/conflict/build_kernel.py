"""Build the private Kaggle T4 x2 kernel for this study (does not push). Reuses the setup half of ../capture/kernel_main.py."""
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, CAP = HERE.parents[3], HERE.parent / "capture"
OUT = Path.home() / "working_space/.work/biometrics/stage_conflict"
FILES = ["seminar2/train_synthaspoof.py", "seminar2/data/synthaspoof.py", "seminar2/eval/__init__.py", "seminar2/eval/metrics.py",
         "seminar2/eval/plots.py", "seminar2/models/__init__.py", "seminar2/models/fsl_core.py", "seminar2/models/fsl_variants.py",
         "seminar2/lanes/kiet/patches/ablation_switches.py", "seminar2/lanes/minh/patches/sim_per_sample.py",
         "seminar2/lanes/minh/patches/spectral_block.py",
         *[f"seminar2/lanes/quy/capture/{f}" for f in ("bands.py", "framecache.py", "train_capture.py", "diag.py", "test_bands.py")],
         *[f"seminar2/lanes/quy/conflict/{f}" for f in ("probe.py", "train_joint.py", "verdict.py", "PREREG.md")]]
TAIL = '''
P = f"{REPO}/seminar2/lanes/quy/conflict"


def batch(jobs):
    """Run (name, command) jobs, one per GPU; stop everything at the first failure."""
    jobs, act, free = list(jobs), {}, list(range(n_gpu))
    while jobs or act:
        while jobs and free:
            g, (name, cmd) = free.pop(0), jobs.pop(0)
            p = subprocess.Popen("exec " + cmd, shell=True, stdout=open(f"{W}/{name}.log", "w"), stderr=subprocess.STDOUT, cwd=REPO,
                                 env={**ENV, "CUDA_VISIBLE_DEVICES": str(g)})
            PROCS.append(p)
            act[g] = (name, p, time.time())
            log(f"start {name} gpu{g}")
        time.sleep(5)
        for g, (name, p, t) in list(act.items()):
            if p.poll() is None:
                continue
            S["results"].append({"name": name, "rc": p.returncode, "min": round((time.time() - t) / 60, 1)})
            save()
            log(f"done {S['results'][-1]}\\n" + open(f"{W}/{name}.log").read()[-1500:])
            if p.returncode:
                [q.kill() for q in PROCS]
                die(f"{name} failed")
            del act[g]
            free.append(g)


def study(tag, seeds, steps, extra, pargs):
    jobs = []
    for s in seeds:
        for m in ("fsl_official", "erm"):
            jobs.append((f"{tag}train_{m}_s{s}",
                         f"{sys.executable} {P}/train_joint.py --nuaa-train {NUAA} {COMMON} --model {m} --seed {s} --split-seed 2022 "
                         f"--steps {steps} --run-tag {m}_joint --out-dir {W}/{tag}{m}_s{s} --workers 2 --require-boxes "
                         f"--expected-box-keys 103797 {extra}"))
    batch(jobs)
    root = f"{TMP}/{tag}ck"
    for kind, files in (("joint", [f for s in seeds for f in glob.glob(f"{W}/{tag}*_s{s}/*_final_s{s}.pt")]),
                        ("synth", [f for s in seeds for f in glob.glob(f"/kaggle/input/**/*_final_s{s}.pt", recursive=True)])):
        assert len(files) == 2 * len(seeds), (kind, files)
        for f in files:
            m = "erm" if os.path.basename(f).startswith("erm") else "fsl"
            os.makedirs(f"{root}/{m}/{kind}", exist_ok=True)
            os.symlink(f, f"{root}/{m}/{kind}/{os.path.basename(f)}")
    batch([(f"{tag}probe_{m}", f"{sys.executable} {P}/probe.py {COMMON} --ckpt-root {root}/{m} --out {W}/{tag}probe_{m} {pargs}")
           for m in ("fsl", "erm")])
    print(sh(f"{sys.executable} {P}/verdict.py {W}/{tag}probe_fsl/probe.json {W}/{tag}probe_erm/probe.json")[1], flush=True)


batch([("selftest", f"{sys.executable} {P}/probe.py")])
study("smoke_", [2022], 40, "--val-every 40 --log-every 10 --max-dev-samples 200 --max-test-samples 200 --crossdata-limit 16",
      "--n 40 --crossdata-limit 16")
for f in glob.glob(f"{W}/smoke_*/*.pt"):
    os.remove(f)
log("SMOKE OK")
study("", [2022, 2023, 2024], 4000, "--val-every 1000", "")
for f in glob.glob(f"{W}/*/*_best_s*.pt"):
    os.remove(f)
S["done"] = True
save()
log("ALL DONE")
'''
bundle = {f: (ROOT / f).read_text() for f in FILES}
boxes = ROOT / "seminar2/lanes/minh/data/synthaspoof_mtcnn_boxes.json.gz"
consts = {"RUNS": [], "STEPS": 4000, "EXTRA": "", "DIAG_ARGS": "", "DEADLINE_H": 10,
          "SHA256": {f: hashlib.sha256(t.encode()).hexdigest()[:16] for f, t in bundle.items()},
          "NUAA_ID": (ROOT / "seminar2/data/.nuaa_drive_id").read_text().strip(),
          "BOXES_SHA256": hashlib.sha256(gzip.open(boxes, "rb").read()).hexdigest()}
setup = (CAP / "kernel_main.py").read_text().split("queue, active, free")[0]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "kernel.py").write_text("".join(f"{k} = {v!r}\n" for k, v in consts.items()) + "BUNDLE = " + json.dumps(bundle) + "\n" + setup + TAIL)
me = "nguyenlamphuquy"
(OUT / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{me}/bm-quy-conflict", "title": "bm-quy-conflict", "code_file": "kernel.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": ["tapakah68/anti-spoofing", "trainingdatapro/anti-spoofing-live", "tapakah68/monitors-replay-attacks-dataset",
                        "axondata/liveness-detection-real-and-display-attacks-5k", "axondata/3d-mannequin-dataset-for-liveness-detection",
                        f"{me}/bm-quy-boxes", f"{me}/bm-quy-ckpt"],
    "competition_sources": [], "kernel_sources": [f"{me}/bm-synthaspoof-fetch"]}, indent=1))
compile((OUT / "kernel.py").read_text(), "kernel.py", "exec")
print(OUT)
