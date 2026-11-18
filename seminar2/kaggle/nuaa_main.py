"""Open-data track on Kaggle: FSL (official code, patched) vs a plain ResNet-18 on
the NUAA Photograph Imposter Database, official train/test split, several seeds.

The builder injects BUNDLE (helper files) and NUAA_ID (Google Drive file id of the
official Detectedface archive; kept out of the repository because the NUAA terms
forbid redistributing the link).
Output: /kaggle/working/nuaa_results.json, logs, and the FSL checkpoint of the
first seed for the demo.
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

W = "/kaggle/working"
REPO = "/kaggle/tmp/UniDefense"
COMMIT = "6213c4e"
DATA = "/kaggle/tmp/nuaa_ocim"
SEEDS = [2022, 2023, 2024]
try:
    ONLY_SEED  # noqa: F821  (set by build_kernel.py --only-seed)
except NameError:
    ONLY_SEED, ONLY_MODEL, CPU = None, None, False
try:
    MC_STEPS  # noqa: F821  (set by build_kernel.py --mc-steps)
except NameError:
    MC_STEPS = None
try:
    SAVE_ALL  # noqa: F821  (single-seed kernels keep every checkpoint for the cross-data test)
except NameError:
    SAVE_ALL = False
try:
    LAMBDA_LF  # noqa: F821  (set by build_kernel.py --lambda-lf; 0 removes the frequency-shortcut loss)
except NameError:
    LAMBDA_LF = None
if ONLY_SEED:
    SEEDS = [ONLY_SEED]
MODELS = [ONLY_MODEL] if ONLY_MODEL else ["fsl", "erm"]
STEPS, VAL = 3000, 250
t0 = time.time()
R = {"protocol": "NUAA official split (train: client+imposter train lists, test: client+imposter test lists), per-image metrics",
     "steps": STEPS, "val_every": VAL, "seeds": SEEDS, "fsl": [], "erm": []}


def sh(cmd, log=None, cwd=None, env=None, timeout=None):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd, timeout=timeout,
                           env={**os.environ, **(env or {})})
        rc, txt = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:  # keep what was logged; records.txt survives on disk
        rc, txt = -9, (e.stdout or b"").decode(errors="ignore") if isinstance(e.stdout, bytes) else (e.stdout or "")
    if log:
        open(f"{W}/{log}", "w").write(txt)
    return rc, txt


def save():
    R["wall_h"] = round((time.time() - t0) / 3600, 2)
    json.dump(R, open(f"{W}/nuaa_results.json", "w"), indent=1)


os.makedirs("/kaggle/tmp", exist_ok=True)
for n, b in BUNDLE.items():  # noqa: F821
    open(f"/kaggle/tmp/{n}", "w").write(b)
R["gpu"] = sh("nvidia-smi -L")[1].strip()
if "GPU" not in R["gpu"] and not CPU:
    R["abort"] = "no GPU"; save(); sys.exit(42)
R["device"] = "cpu" if CPU else "gpu"
R["pip"] = sh("pip install -q albumentations==1.4.2 lmdb==1.4.1 timm==0.9.16 gdown 2>&1 | tail -2")[0]
sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO} && cd {REPO} && git checkout -q {COMMIT}")
R["commit"] = sh(f"cd {REPO} && git log -1 --format=%H")[1].strip()
R["patch"] = sh(f"python /kaggle/tmp/apply_compat.py {REPO}")[1].strip().splitlines()
if CPU:
    # CPU port of the official engine, kernel only: no SyncBatchNorm or CUDA device, gloo instead of nccl
    for fn, a_, b_ in [("engine/abstract_engine.py", "torch.cuda.set_device(self.local_rank)", "pass"),
                       ("engine/ocim_engine.py", 'torch.device("cuda:" + str(self.local_rank))', 'torch.device("cpu")'),
                       ("engine/ocim_engine.py", "torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model).to(self.device)", "self.model.to(self.device)"),
                       ("engine/ocim_engine.py", "device_ids=[self.local_rank]", "device_ids=None"),
                       ("config_template/ocim/model_fsl.yml", "backend: nccl", "backend: gloo")]:
        s_ = open(f"{REPO}/{fn}").read(); n_ = s_.count(a_)
        R.setdefault("cpu_patch", []).append(f"{fn}: {a_[:40]} x{n_}")
        open(f"{REPO}/{fn}", "w").write(s_.replace(a_, b_))
os.makedirs(f"{REPO}/ckpt", exist_ok=True)
sh(f"wget -q -O {REPO}/ckpt/resnet18-5c106cde.pth https://download.pytorch.org/models/resnet18-5c106cde.pth")

rc, out = sh(f"cd /kaggle/tmp && python -c \"import gdown; gdown.download(id='{NUAA_ID}', output='nuaa_det.zip', quiet=True)\" && unzip -q -o nuaa_det.zip && ls", log="nuaa_download.log")  # noqa: F821
src = glob.glob("/kaggle/tmp/**/client_train_face.txt", recursive=True)
if rc != 0 or not src:
    R["abort"] = "NUAA download failed"; save(); sys.exit(1)
rc, out = sh(f"python /kaggle/tmp/prepare_nuaa.py --src {os.path.dirname(src[0])} --root {DATA}", log="nuaa_prepare.log")
R["data"] = out.strip().splitlines()
save()

os.makedirs(f"{REPO}/config/ocim", exist_ok=True)
d = open(f"{REPO}/config_template/ocim/data_m.yml").read().replace("root: /path/to/data", f"root: {DATA}")
d = re.sub(r"train_dataset: \[.*?\]", "train_dataset: [O]", d)
d = re.sub(r"num_steps: \d+", f"num_steps: {STEPS}", d)
d = re.sub(r"val_steps: \d+", f"val_steps: {VAL}", d)
d = re.sub(r"log_steps: \d+", "log_steps: 50", d)
open(f"{REPO}/config/ocim/data_nuaa.yml", "w").write(d)
R["config_data"] = d
ENV = {"OMP_NUM_THREADS": str(os.cpu_count() or 4), "WANDB_MODE": "offline", "WANDB_SILENT": "true", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}

for seed in SEEDS:
  if "fsl" in MODELS:
      sh(f"sed -i 's/seed=[0-9]\\+/seed={seed}/' {REPO}/dataset/ocim.py {REPO}/dataset/abstract_dataset.py")
      # the engine re-seeds with fixed_randomness(seed=42) after building data and model, which would make
      # sampling, augmentation and DFM masks identical across seeds; make that seed follow the run seed too
      sh(f"sed -i 's/def fixed_randomness(seed=[0-9]*)/def fixed_randomness(seed={seed})/' {REPO}/engine/abstract_engine.py")
      m = open(f"{REPO}/config_template/ocim/model_fsl.yml").read()
      m = re.sub(r'file: ".*?"', f'file: "{REPO}/config/ocim/data_nuaa.yml"', m)
      m = re.sub(r"id: \S+", f"id: NUAA_s{seed}", m)
      if MC_STEPS:
          m = re.sub(r"mc_steps: \d+", f"mc_steps: {MC_STEPS}", m)
          R["mc_steps"] = MC_STEPS
      if LAMBDA_LF is not None:
          m, n = re.subn(r"lambda_lf: [0-9.]+", f"lambda_lf: {LAMBDA_LF}", m)
          assert n == 1, "lambda_lf not found in model_fsl.yml"
          R["lambda_lf"] = LAMBDA_LF
      open(f"{REPO}/config/ocim/model_nuaa.yml", "w").write(m)
      t = time.time()
      rc, out = sh("torchrun --nproc_per_node=1 --master_port 10020 main.py --config config/ocim/model_nuaa.yml --engine OCIM --offline",
                   log=f"fsl_train_s{seed}.log", cwd=REPO, env={**ENV, "PYTHONHASHSEED": str(seed)}, timeout=(11 if CPU else 4) * 3600)
      rec = f"{REPO}/runs/FSL/NUAA_s{seed}/records.txt"
      txt = out + (open(rec).read() if os.path.exists(rec) else "")
      ev = {int(s): dict(step=int(s), hter=float(h), auc=float(a)) for s, h, a in
            re.findall(r"Eval Step (\d+), EER \S+, HTER (\S+), TPR5% \S+, AUC (\S+),", txt)}
      ev = [ev[k] for k in sorted(ev)]  # the same lines appear in stdout and records.txt
      f = {"seed": seed, "rc": rc, "train_min": round((time.time() - t) / 60, 1), "evals": ev}
      if ev:
          f["best_by_code_rule"] = max(ev, key=lambda e: e["auc"] - e["hter"])
          f["final"] = ev[-1]
      R["fsl"].append(f); save()
      if seed == 2022 or SAVE_ALL:
          sh(f"cp {REPO}/runs/FSL/NUAA_s{seed}/best_model.bin {W}/fsl_nuaa_best_s{seed}.bin")
          sh(f"cp {REPO}/runs/FSL/NUAA_s{seed}/latest_model.bin {W}/fsl_nuaa_final_s{seed}.bin")
  if "erm" in MODELS:
    t = time.time()
    keep = f" --save-best {W}/erm_nuaa_best_s{seed}.bin --save-final {W}/erm_nuaa_final_s{seed}.bin" if (seed == 2022 or SAVE_ALL) else ""
    rc, out = sh(f"python /kaggle/tmp/erm_resnet18.py --repo {REPO} --data-cfg {REPO}/config/ocim/data_nuaa.yml "
                 f"--steps {STEPS} --val {VAL} --seed {seed} --out {W}/erm_s{seed}.json" + keep, log=f"erm_s{seed}.log", timeout=(11 if CPU else 3) * 3600)
    e = json.load(open(f"{W}/erm_s{seed}.json")) if os.path.exists(f"{W}/erm_s{seed}.json") else {"rc": rc}
    e["train_min"] = round((time.time() - t) / 60, 1)
    R["erm"].append(e); save()


def agg(rows, key):
    import statistics as st
    v = [r[key] for r in rows if key in r]
    out = {}
    for metric in ("auc", "hter"):
        xs = [x[metric] * 100 for x in v]
        if xs:
            out[metric] = (round(st.mean(xs), 2), round(st.pstdev(xs), 2), len(xs))
    return out


R["summary"] = {m: {k: agg(R[m], k) for k in ("best_by_code_rule", "final")} for m in ("fsl", "erm")}
save()
