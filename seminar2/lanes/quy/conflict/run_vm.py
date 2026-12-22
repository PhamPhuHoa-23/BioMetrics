"""One seed on one A100 machine: self test, smoke, joint training of FSL and ResNet-18, probe.  python run_vm.py SEED [--no-smoke]"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

B, SEED = "/opt/b", int(sys.argv[1])
R, OUT = f"{B}/repo", f"{B}/study"
P = f"{R}/seminar2/lanes/quy/conflict"
NUAA = os.path.dirname(glob.glob(f"{B}/nuaa/**/client_test_face.txt", recursive=True)[0])
COMMON = (f"--unidefense-repo {B}/UniDefense --zip {B}/raw.zip --boxes {R}/seminar2/lanes/minh/data/synthaspoof_mtcnn_boxes.json.gz "
          f"--pretrained {B}/resnet18-5c106cde.pth --crossdata-root {B}/input --nuaa-dir {NUAA}")
ENV = {**os.environ, "PYTHONPATH": R, "PYTHONHASHSEED": "0", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "OMP_NUM_THREADS": "2"}
MODELS = ("fsl_official", "erm")
T0, S = time.time(), {"seed": SEED, "jobs": []}


def log(m):
    print(f"[+{(time.time() - T0) / 60:.1f}m] {m}", flush=True)


def run(jobs):
    live = []
    for name, cmd in jobs:
        f = f"{OUT}/logs/{name}.log"
        live.append((name, f, time.time(), subprocess.Popen(f"exec {sys.executable} {cmd}", shell=True, stdout=open(f, "w"),
                                                            stderr=subprocess.STDOUT, cwd=R, env=ENV)))
        log(f"start {name}")
    while live:
        time.sleep(2)
        for j in [j for j in live if j[3].poll() is not None]:
            live.remove(j)
            S["jobs"].append({"name": j[0], "rc": j[3].returncode, "min": round((time.time() - j[2]) / 60, 1)})
            log(f"done {S['jobs'][-1]}")
            if j[3].returncode:
                print(open(j[1]).read()[-2500:])
                [k[3].kill() for k in live]
                print("MARK_FAIL", j[0], flush=True)
                sys.exit(1)


def study(tag, steps, pargs):
    d = lambda m: f"{OUT}/{tag}joint_{m}_s{SEED}"
    run([(f"{tag}train_{m}_s{SEED}", f"{P}/train_joint.py --nuaa-train {NUAA} {COMMON} --model {m} --seed {SEED} --split-seed 2022 "
          f"--run-tag {m}_joint --out-dir {d(m)} --workers 5 --require-boxes --expected-box-keys 103797 {steps}") for m in MODELS])
    for m in MODELS:
        for kind, src in (("joint", d(m)), ("synth", f"{B}/ckpt")):
            if not os.path.exists(f"{src}/{m}_final_s{SEED}.pt"):      # comparison only: the rules use the joint models
                log(f"NO {kind} checkpoint for {m}, skipped")
                assert kind == "synth"
                continue
            os.makedirs(f"{B}/{tag}ck/{m}/{kind}", exist_ok=True)
            os.symlink(f"{src}/{m}_final_s{SEED}.pt", f"{B}/{tag}ck/{m}/{kind}/{m}_final_s{SEED}.pt")
    run([(f"{tag}probe_{m}_s{SEED}", f"{P}/probe.py {COMMON} --ckpt-root {B}/{tag}ck/{m} --out {OUT}/{tag}probe_{m}_s{SEED} {pargs}")
         for m in MODELS])


os.makedirs(f"{OUT}/logs")
S["versions"] = subprocess.run([sys.executable, "-c", "import torch,cv2,timm,sklearn;print(torch.__version__,torch.cuda.get_device_name(0),"
                                "cv2.__version__,timm.__version__,sklearn.__version__)"], capture_output=True, text=True).stdout.strip()
log(S["versions"])
run([("selftest", f"{P}/probe.py")])
if "--no-smoke" not in sys.argv:
    study("smoke_", "--steps 40 --val-every 40 --log-every 10 --max-dev-samples 200 --max-test-samples 200 --crossdata-limit 16",
          "--n 40 --crossdata-limit 16")
    for f in glob.glob(f"{OUT}/smoke_*"):
        shutil.rmtree(f)
    print("MARK_SMOKE_OK", flush=True)
study("", "--steps 4000 --val-every 1000", "")
S["wall_min"] = round((time.time() - T0) / 60, 1)
json.dump(S, open(f"{OUT}/logs/status_s{SEED}.json", "w"), indent=1)
log("finished")
print("MARK_DONE", flush=True)
