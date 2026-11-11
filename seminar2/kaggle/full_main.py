"""Full reproduction run of one OCIM protocol on Kaggle (body of the kernel).

The builder injects BUNDLE (helper files) and PROTOCOL (target domain: M, C, I or O)
and DATA_SLUG (the private Kaggle dataset holding the prepared OCIM root, built
with seminar2/data/prepare_ocim.py). Config follows the paper and the official
templates: 8000 steps, AdamW 1e-4, weight decay 5e-5, lambda_lf 1.0,
lambda_triplet 0.1, batch 10 per (domain, class), K = mc_steps from the config.
Output: /kaggle/working/result_<PROTOCOL>.json plus training and test logs.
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
SEED = int(globals().get("SEED_OVERRIDE") or os.environ.get("SEED", "2022"))
t0 = time.time()
res = {"protocol": PROTOCOL, "seed": SEED, "data": DATA_SLUG, "mc_steps": MC_STEPS or 3}  # noqa: F821


def sh(cmd, log=None, cwd=None, env=None, timeout=None):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd, timeout=timeout,
                       env={**os.environ, **(env or {})})
    if log:
        open(f"{W}/{log}", "w").write(p.stdout + p.stderr)
    return p.returncode, p.stdout + p.stderr


def save():
    res["wall_h"] = round((time.time() - t0) / 3600, 2)
    json.dump(res, open(f"{W}/result_{PROTOCOL}.json", "w"), indent=1)  # noqa: F821


os.makedirs("/kaggle/tmp", exist_ok=True)
for n, b in BUNDLE.items():  # noqa: F821
    open(f"/kaggle/tmp/{n}", "w").write(b)
res["gpu"] = sh("nvidia-smi -L")[1].strip()
if "GPU" not in res["gpu"]:
    res["abort"] = "no GPU"
    save()
    sys.exit(42)
sh("pip install -q albumentations==1.4.2 lmdb==1.4.1 timm==0.9.16")
sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO} && cd {REPO} && git checkout -q {COMMIT}")
res["patch"] = sh(f"python /kaggle/tmp/apply_compat.py {REPO}")[1].strip().splitlines()
# The released code fixes seed=2022 in the dataset constructors, which also seed
# numpy/torch before the model is built; change that default to vary the run.
if SEED != 2022:
    sh(f"sed -i 's/seed=2022/seed={SEED}/' {REPO}/dataset/ocim.py {REPO}/dataset/abstract_dataset.py")
sh(f"sed -i 's/def fixed_randomness(seed=[0-9]*)/def fixed_randomness(seed={SEED})/' {REPO}/engine/abstract_engine.py")
res["seed_lines"] = sh(f"grep -n 'seed=' {REPO}/dataset/ocim.py")[1].strip().splitlines()
os.makedirs(f"{REPO}/ckpt", exist_ok=True)
sh(f"wget -q -O {REPO}/ckpt/resnet18-5c106cde.pth https://download.pytorch.org/models/resnet18-5c106cde.pth")

# Kaggle mounts datasets under /kaggle/input/<slug>/ or /kaggle/input/datasets/<owner>/<slug>/; search both
cands = [p for p in glob.glob("/kaggle/input/**/lmdb", recursive=True) if DATA_SLUG.split("/")[-1] in p]  # noqa: F821
res["lmdb_candidates"] = cands
if not cands:
    res["abort"] = "prepared OCIM dataset (folder with lmdb/) not found under /kaggle/input"; save(); sys.exit(1)
data_root = os.path.dirname(cands[0])
os.makedirs(f"{REPO}/config/ocim", exist_ok=True)
d = open(f"{REPO}/config_template/ocim/data_{PROTOCOL.lower()}.yml").read().replace("root: /path/to/data", f"root: {data_root}")  # noqa: F821
open(f"{REPO}/config/ocim/data.yml", "w").write(d)
m = open(f"{REPO}/config_template/ocim/model_fsl.yml").read()
m = re.sub(r'file: ".*?"', f'file: "{REPO}/config/ocim/data.yml"', m)
if MC_STEPS:  # noqa: F821
    m = re.sub(r"mc_steps: \d+", f"mc_steps: {MC_STEPS}", m)  # noqa: F821
m = re.sub(r"id: \S+", f"id: FAS_{PROTOCOL}_s{SEED}_k{MC_STEPS or 3}", m)  # noqa: F821
open(f"{REPO}/config/ocim/model.yml", "w").write(m)
res["config_data"], res["config_model"] = d, m
save()

ENV = {"WANDB_MODE": "offline", "WANDB_SILENT": "true", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
       "PYTHONHASHSEED": str(SEED)}  # model init is seeded through the dataset constructors
rc, out = sh("torchrun --nproc_per_node=1 --master_port 10010 main.py --config config/ocim/model.yml --engine OCIM --offline",
             log=f"train_{PROTOCOL}.log", cwd=REPO, env=ENV, timeout=11 * 3600)  # noqa: F821
res["train_rc"] = rc
res["evals"] = [dict(step=int(s), hter=float(h), auc=float(a)) for s, h, a in
                re.findall(r"Eval Step (\d+), EER \S+, HTER (\S+), TPR5% \S+, AUC (\S+),", out)]
save()
rc, out = sh("python main.py --config config/ocim/model.yml --engine OCIM --test -r 0", log=f"test_{PROTOCOL}.log", cwd=REPO, env=ENV)
t = re.findall(r"Test \| EER ([\d.]+), HTER ([\d.]+), TPR 5% ([\d.]+), AUC ([\d.]+)", out)
res["test"] = dict(eer=float(t[-1][0]), hter=float(t[-1][1]), tpr5=float(t[-1][2]), auc=float(t[-1][3])) if t else None
res["paper_table1"] = {"M": (5.95, 98.52), "C": (7.33, 97.86), "I": (5.45, 98.77), "O": (10.88, 96.29)}[PROTOCOL]  # noqa: F821
sh(f"cp {REPO}/runs/FSL/*/best_model.bin {W}/best_model_{PROTOCOL}.bin")  # noqa: F821
save()
