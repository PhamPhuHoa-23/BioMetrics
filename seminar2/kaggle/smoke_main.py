"""Kaggle smoke run for the Seminar 2 reproduction (body of the kernel; the
builder prepends the bundled helper files).

Stages (each recorded in /kaggle/working/smoke_report.json):
  0. hardware and library versions
  1. clone official UniDefense at the pinned commit
  2. synthetic OCIM data (format check only, not a reproduction)
  3. UNPATCHED code, 3 steps: records whether the released code runs as is
  4. PATCHED code, short training with periodic validation on the held-out domain
  5. test mode on the best checkpoint
  6. parameter / FLOPs count of FSL (analysis/fsl_cost.py)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

W = "/kaggle/working"
REPO = "/kaggle/tmp/UniDefense"
COMMIT = "6213c4e"
DATA = "/kaggle/tmp/ocim_syn"
STEPS = int(os.environ.get("SMOKE_STEPS", "300"))
VAL_STEPS = int(os.environ.get("SMOKE_VAL", "100"))
report = {"stages": {}}
t_start = time.time()


def save():
    report["wall_s"] = round(time.time() - t_start, 1)
    with open(f"{W}/smoke_report.json", "w") as f:
        json.dump(report, f, indent=1)


def sh(cmd, log=None, timeout=None, env=None, cwd=None):
    t = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, **(env or {})}, cwd=cwd)
    out = p.stdout + p.stderr
    if log:
        with open(f"{W}/{log}", "w") as f:
            f.write(out)
    return p.returncode, out, round(time.time() - t, 1)


def stage(name, **kv):
    report["stages"][name] = kv
    print(f"== {name}: {kv}", flush=True)
    save()


os.makedirs("/kaggle/tmp", exist_ok=True)
for name, body in BUNDLE.items():  # noqa: F821  (injected by the builder)
    with open(f"/kaggle/tmp/{name}", "w") as f:
        f.write(body)

# 0. hardware and versions
rc, smi, _ = sh("nvidia-smi -L")
stage("hardware", nvidia_smi=smi.strip(), python=sys.version.split()[0])

rc, out, dt = sh("pip install -q albumentations==1.4.2 lmdb==1.4.1 timm==0.9.16 2>&1 | tail -3", log="pip.log")
import torch  # noqa: E402
stage("versions", pip_rc=rc, pip_s=dt, torch=torch.__version__, cuda=torch.version.cuda,
      gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if torch.cuda.device_count() == 0:
    stage("abort", reason="no GPU granted")
    sys.exit(42)

# 1. clone the official code at the pinned commit
shutil.rmtree(REPO, ignore_errors=True)
rc, out, dt = sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO} && cd {REPO} && git checkout -q {COMMIT} && git log -1 --format=%H")
stage("clone", rc=rc, commit=out.strip()[-40:], s=dt)
os.makedirs(f"{REPO}/ckpt", exist_ok=True)
rc, out, dt = sh(f"wget -q -O {REPO}/ckpt/resnet18-5c106cde.pth https://download.pytorch.org/models/resnet18-5c106cde.pth && sha256sum {REPO}/ckpt/resnet18-5c106cde.pth")
stage("resnet18_imagenet", rc=rc, sha256=out.split()[0] if out else None, s=dt)

# 2. synthetic data
rc, out, dt = sh(f"python /kaggle/tmp/make_synthetic_ocim.py --root {DATA} --videos 20 --frames 10", log="synthetic.log")
stage("synthetic_data", rc=rc, s=dt, log_tail=out.strip().splitlines()[-4:])
if rc != 0:
    stage("abort", reason="synthetic data generation failed")
    sys.exit(1)


def write_configs(tag, steps, val_steps):
    os.makedirs(f"{REPO}/config/ocim", exist_ok=True)
    src = open(f"{REPO}/config_template/ocim/data_m.yml").read()
    src = src.replace("root: /path/to/data", f"root: {DATA}")
    src = re.sub(r"num_steps: \d+", f"num_steps: {steps}", src)
    src = re.sub(r"log_steps: \d+", f"log_steps: {min(50, steps)}", src)
    src = re.sub(r"val_steps: \d+", f"val_steps: {val_steps}", src)
    dpath = f"{REPO}/config/ocim/data_m_{tag}.yml"
    open(dpath, "w").write(src)
    m = open(f"{REPO}/config_template/ocim/model_fsl.yml").read()
    m = re.sub(r'file: ".*?"', f'file: "{dpath}"', m)
    m = re.sub(r"id: \S+", f"id: smoke_{tag}", m)
    m = m.replace("num_workers", "num_workers")
    mpath = f"{REPO}/config/ocim/model_fsl_{tag}.yml"
    open(mpath, "w").write(m)
    return mpath


ENV = {"WANDB_MODE": "offline", "WANDB_SILENT": "true", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
TRAIN = "torchrun --nproc_per_node=1 --master_port {port} main.py --config {cfg} --engine OCIM --offline"

# 3. the released code, unchanged
cfg = write_configs("orig", 3, 1000)
rc, out, dt = sh(TRAIN.format(port=10001, cfg=cfg), log="orig_train.log", timeout=1200, env=ENV, cwd=REPO)
errs = [l for l in out.splitlines() if re.search(r"Error|error:|Traceback", l)]
stage("unpatched_released_code", rc=rc, s=dt, error_lines=errs[-6:])

# 3b. only the two runtime fixes (iterator, torchrun): isolates the engine routing bug
cfg_i = write_configs("iterfix", 3, 1000)
shutil.rmtree(REPO + "_iterfix", ignore_errors=True)
sh(f"cp -r {REPO} {REPO}_iterfix && rm -rf {REPO}_iterfix/runs")
rc, out, _ = sh(f"python /kaggle/tmp/apply_compat.py {REPO}_iterfix --only 2,3")
rc, out, dt = sh(TRAIN.format(port=10003, cfg=cfg_i.replace(REPO, REPO + "_iterfix")), log="iterfix_train.log",
                 timeout=1200, env=ENV, cwd=REPO + "_iterfix")
errs = [l for l in out.splitlines() if re.search(r"Error|error:|Traceback", l)]
stage("released_code_with_runtime_fixes_only", rc=rc, s=dt, error_lines=errs[-6:])

# 4. patched code
rc, out, _ = sh(f"python /kaggle/tmp/apply_compat.py {REPO}")
stage("patch", rc=rc, out=out.strip().splitlines())
cfg = write_configs("patched", STEPS, VAL_STEPS)
rc, out, dt = sh(TRAIN.format(port=10002, cfg=cfg), log="patched_train.log", timeout=6 * 3600, env=ENV, cwd=REPO)
evals = re.findall(r"Eval Step (\d+), EER ([\d.]+), HTER ([\d.]+), TPR5% ([\d.]+).*?AUC ([\d.]+)", out)
errs = [l for l in out.splitlines() if re.search(r"Error|Traceback", l)]
stage("patched_train", rc=rc, s=dt, steps=STEPS, sec_per_step=round(dt / STEPS, 3),
      evals=[dict(step=int(s), eer=float(e), hter=float(h), auc=float(a)) for s, e, h, _t, a in evals],
      error_lines=errs[-6:], note="synthetic data, protocol O&C&I -> M; not a reproduction number")

# 5. test mode
rc, out, dt = sh(f"python main.py --config {cfg} --engine OCIM --test -r 0", log="patched_test.log", timeout=1800, env=ENV, cwd=REPO)
txt = out + "".join(open(p).read() for p in __import__("glob").glob(f"{REPO}/runs/*/smoke_patched/test.txt"))
tests = re.findall(r"Test \| EER ([\d.]+), HTER ([\d.]+).*?AUC ([\d.]+)", txt)
errs = [l for l in out.splitlines() if re.search(r"Error|Traceback", l)]
stage("patched_test", rc=rc, s=dt, result=tests[-1] if tests else None, error_lines=errs[-6:])

# 6. cost of the model
rc, out, dt = sh(f"python /kaggle/tmp/fsl_cost.py {REPO}", log="fsl_cost.log", timeout=1800)
stage("fsl_cost", rc=rc, s=dt, out=out.strip().splitlines()[-15:])

for d in ("runs",):
    if os.path.isdir(f"{REPO}/{d}"):
        rc, _, _ = sh(f"cd {REPO} && find runs -name '*.txt' | tar czf {W}/run_logs.tgz -T -")
pt = report["stages"].get("patched_train", {})
full = pt.get("sec_per_step") if pt.get("rc") == 0 else None
if full:
    report["estimate_full_8000_steps_h"] = round(full * 8000 / 3600, 2)
stage("done")
