"""Prepare one NUAA run of the original UniDefense code, exactly as seminar2/kaggle/nuaa_main.py does, and print
every change so it can be read on screen.

  python seminar2/lanes/quy/video/nuaa_config.py --repo docs/UniDefense --data $DATA --seed 2022

What it does (same as nuaa_main.py, which produced the NUAA results in the report):
  1. data config: config_template/ocim/data_m.yml with root=<data>, train_dataset [O] (NUAA train split in slot O),
     num_steps 3000, val_steps 250, log_steps 50;
  2. model config: config_template/ocim/model_fsl.yml pointed at that data config, run id NUAA_s<seed>;
  3. seeds: dataset seed and the engine's fixed_randomness seed set to <seed> (the released code hard-codes 2022/42);
  4. ImageNet ResNet-18 weights into <repo>/ckpt/ (the released code loads them from there).
"""
import argparse
import os
import re
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--seed", type=int, default=2022)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--val", type=int, default=250)
a = ap.parse_args()
R = os.path.abspath(a.repo)  # the model config stores this path and torchrun runs from inside the repo
a.data = os.path.abspath(a.data)


def sub(path, pattern, repl, count_expected=None):
    s = open(path).read()
    s2, n = re.subn(pattern, repl, s)
    if count_expected is not None and n != count_expected:
        raise SystemExit(f"{path}: expected {count_expected} match(es) of {pattern!r}, found {n}")
    open(path, "w").write(s2)
    print(f"  {os.path.relpath(path, R)}: {pattern!r} -> {repl!r} ({n}x)")


os.makedirs(f"{R}/config/ocim", exist_ok=True)
d = open(f"{R}/config_template/ocim/data_m.yml").read().replace("root: /path/to/data", f"root: {a.data}")
d = re.sub(r"train_dataset: \[.*?\]", "train_dataset: [O]", d)
d = re.sub(r"num_steps: \d+", f"num_steps: {a.steps}", d)
d = re.sub(r"val_steps: \d+", f"val_steps: {a.val}", d)
d = re.sub(r"log_steps: \d+", "log_steps: 50", d)
open(f"{R}/config/ocim/data_nuaa.yml", "w").write(d)
print(f"[1] config/ocim/data_nuaa.yml: root={a.data}, train=[O] (NUAA train), test=[M] (NUAA test), "
      f"steps={a.steps}, val every {a.val}")

m = open(f"{R}/config_template/ocim/model_fsl.yml").read()
m = re.sub(r'file: ".*?"', f'file: "{R}/config/ocim/data_nuaa.yml"', m)
m = re.sub(r"id: \S+", f"id: NUAA_s{a.seed}", m)
open(f"{R}/config/ocim/model_nuaa.yml", "w").write(m)
print(f"[2] config/ocim/model_nuaa.yml: FSL as released (mid_depth 256, mc_steps 3), run id NUAA_s{a.seed}")

print(f"[3] seeds -> {a.seed}")
for f in ("dataset/ocim.py", "dataset/abstract_dataset.py"):
    sub(f"{R}/{f}", r"seed=[0-9]+", f"seed={a.seed}")
sub(f"{R}/engine/abstract_engine.py", r"def fixed_randomness\(seed=[0-9]*\)", f"def fixed_randomness(seed={a.seed})", 1)

os.makedirs(f"{R}/ckpt", exist_ok=True)
w = f"{R}/ckpt/resnet18-5c106cde.pth"
if not os.path.exists(w):
    urllib.request.urlretrieve("https://download.pytorch.org/models/resnet18-5c106cde.pth", w)
print(f"[4] ImageNet ResNet-18 weights: {os.path.relpath(w, R)} ({os.path.getsize(w) // 2**20} MB)")
