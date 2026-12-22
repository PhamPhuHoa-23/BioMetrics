"""Run the whole study on one multi-GPU machine:  python run_vm.py [--smoke] [--slots 2]

Order: fsl_official and erm x 3 seeds -> diagnosis per seed -> verdict.py. The five improvement arms start only if the
pre-registered gate passes, with the DFI mode verdict.py names; their checkpoints are then diagnosed the same way.
Every checkpoint (final and best) and every per-image score is kept under OUT/{base,arms}/s<seed>/<tag>_s<seed>/.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/opt/b")
ap.add_argument("--slots", type=int, default=2, help="jobs per GPU")
ap.add_argument("--smoke", action="store_true", help="40 steps, one seed, every arm regardless of the gate")
a = ap.parse_args()
B = a.root
R, UNI, OUT = f"{B}/repo", f"{B}/UniDefense", f"{B}/{'smoke' if a.smoke else 'study'}"
CAP = f"{R}/seminar2/lanes/quy/capture"
NUAA = os.path.dirname(glob.glob(f"{B}/nuaa/**/client_test_face.txt", recursive=True)[0])
COMMON = (f"--unidefense-repo {UNI} --zip {B}/raw.zip --boxes {R}/seminar2/lanes/minh/data/synthaspoof_mtcnn_boxes.json.gz "
          f"--pretrained {B}/resnet18-5c106cde.pth --crossdata-root {B}/input --nuaa-dir {NUAA}")
N_GPU = subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.count("GPU ")
W = max(2, os.cpu_count() // (N_GPU * a.slots) - 1)
SEEDS = (2022,) if a.smoke else (2022, 2023, 2024)
STEPS = "--steps 40 --val-every 40 --log-every 10 --max-dev-samples 200 --max-test-samples 200 --crossdata-limit 16" if a.smoke else "--steps 4000"
DIAG = "--n-per-group 40 --planted-steps 60 --crossdata-limit 40" if a.smoke else ""
ENV = {**os.environ, "PYTHONPATH": R, "PYTHONHASHSEED": "0", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "OMP_NUM_THREADS": "2"}
S, T0 = {"n_gpu": N_GPU, "workers": W, "jobs": []}, time.time()


def log(m):
    print(f"[+{(time.time() - T0) / 60:.1f}m] {m}", flush=True)


def save():
    S["wall_min"] = round((time.time() - T0) / 60, 1)
    json.dump(S, open(f"{OUT}/status.json", "w"), indent=1)


def train(group, tag, model, seed, flags=""):
    d = f"{OUT}/{group}/s{seed}/{tag}_s{seed}"
    return {"name": f"{group}/{tag}_s{seed}", "log": f"{d}/train.log", "needs": [],
            "cmd": f"{CAP}/train_capture.py {COMMON} --model {model} --seed {seed} --split-seed 2022 --run-tag {tag} --out-dir {d} "
                   f"--workers {W} --require-boxes --expected-box-keys 103797 {STEPS} {flags.replace('@NUAA', NUAA)}"}


def diag(group, seed, needs):
    d = f"{OUT}/diag/{group}_s{seed}"
    return {"name": f"diag/{group}_s{seed}", "log": f"{d}/diag.log", "needs": needs,
            "cmd": f"{CAP}/diag.py {COMMON} --ckpt-root {OUT}/{group}/s{seed} --out {d} {DIAG}"}


def run(jobs):
    """Start each job when its needs are done, always on the least loaded GPU."""
    todo, live, done = list(jobs), [], set()
    while todo or live:
        for j in list(todo):
            load = [sum(k["gpu"] == g for k in live) for g in range(N_GPU)]
            if min(load) >= a.slots:
                break
            if not set(j["needs"]) <= done:
                continue
            todo.remove(j)
            j["gpu"], j["t"] = load.index(min(load)), time.time()
            os.makedirs(os.path.dirname(j["log"]), exist_ok=True)
            j["p"] = subprocess.Popen(f"exec {sys.executable} {j['cmd']}", shell=True, stdout=open(j["log"], "w"), stderr=subprocess.STDOUT,
                                      cwd=R, env={**ENV, "CUDA_VISIBLE_DEVICES": str(j["gpu"])})
            live.append(j)
            log(f"start {j['name']} gpu{j['gpu']}")
        time.sleep(2)
        for j in [j for j in live if j["p"].poll() is not None]:
            live.remove(j)
            rc = j["p"].returncode
            S["jobs"].append({"name": j["name"], "rc": rc, "min": round((time.time() - j["t"]) / 60, 1)})
            save()
            log(f"done {S['jobs'][-1]}")
            if rc:
                print(open(j["log"]).read()[-1500:])
                [k["p"].kill() for k in live]
                print("MARK_FAIL", j["name"], flush=True)
                sys.exit(1)
            done.add(j["name"])


def merge(group):
    """One diag.json per group: models from every seed; the planted controls are the same run in each part, keep the first."""
    parts = [json.load(open(f"{OUT}/diag/{group}_s{s}/diag.json")) for s in SEEDS]
    m = parts[0]
    for p in parts[1:]:
        m["models"].update(p["models"])
    f = f"{OUT}/diag/{group}.json"
    json.dump(m, open(f, "w"), indent=1)
    v = subprocess.run([sys.executable, f"{CAP}/verdict.py", f], capture_output=True, text=True)
    open(f"{OUT}/diag/{group}_verdict.json", "w").write(v.stdout)
    if v.returncode:
        print(v.stderr[-1500:], "\nMARK_FAIL verdict", group, flush=True)
        sys.exit(1)
    return json.loads(v.stdout)


os.makedirs(OUT)          # refuses to overwrite an earlier study
S["versions"] = subprocess.run([sys.executable, "-c", "import torch,cv2,timm,albumentations as A,sys;print(sys.version.split()[0],torch.__version__,"
                                "torch.cuda.get_device_name(0),cv2.__version__,timm.__version__,A.__version__)"], capture_output=True, text=True).stdout.strip()
log(f"{N_GPU} GPU, {W} workers per job, {S['versions']}")
base = [train("base", t, t, s) for s in SEEDS for t in ("fsl_official", "erm")]
run(base + [diag("base", s, [f"base/fsl_official_s{s}", f"base/erm_s{s}"]) for s in SEEDS])
v = merge("base")
mode = v["models"]["fsl_official"]["dfi_mode"]
S["gate"], S["dfi_mode"] = v["gate_to_improvement"], mode
save()
log(f"GATE {S['gate']} A2 {v['anchors']['A2_pass']} D1 {v['models']['fsl_official']['D1_blind_spot']} D2 {v['models']['fsl_official']['D2_cause']} mode {mode}")
if S["gate"] or a.smoke:
    arms = [("fsl_dfi", "fsl_official", f"--dfi {mode}"), ("erm_dfi", "erm", f"--dfi {mode}"), ("fsl_codec", "fsl_official", "--codec-aug 0.5"),
            ("erm_codec", "erm", "--codec-aug 0.5"), ("erm_reallive", "erm", "--real-live 0.25 @NUAA")]
    if a.smoke:
        arms.append(("fsl_dfiother", "fsl_official", f"--dfi {'amplitude' if mode == 'energy' else 'energy'}"))
    tr = [train("arms", t, m, s, f) for t, m, f in arms for s in SEEDS]
    run(tr + [diag("arms", s, [f"arms/{t}_s{s}" for t, _, _ in arms]) for s in SEEDS])
    merge("arms")
S["done"] = True
save()
log("finished")
print("MARK_DONE", flush=True)
