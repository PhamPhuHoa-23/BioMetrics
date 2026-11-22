"""Run the leave-one-attack-type-out pilot: for every fold and code variant, train FSL on one GPU and record the eval lines.

Requires: variants from make_variants.py (UD_V0..UD_V3), fold roots from prepare_siw_types.py, and a Windows-ported engine
(no wandb, fakedist single process, num_workers 0). Results are appended to <work>/pilot_results.json.

  python run_siw_types.py --work C:/Users/admin/Downloads/FAS_data --folds Replay,Paper,Mannequin --variants V0,V1,V2,V3 --steps 2000
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

ENV = {"WANDB_MODE": "offline", "WANDB_SILENT": "true", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "PYTHONUTF8": "1",
       "OMP_NUM_THREADS": "4", "RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"}
EVAL = re.compile(r"Eval Step (\d+), EER (\S+), HTER (\S+), TPR5% (\S+), AUC (\S+),")


def write_configs(code, fold_root, run_id, steps, val, seed):
    d = open(os.path.join(code, "config_template/ocim/data_m.yml"), encoding="utf-8").read()
    d = d.replace("root: /path/to/data", f"root: {fold_root}")
    d = re.sub(r"O_root: .*", "O_root: SiW-train", d)
    d = re.sub(r"M_root: .*", "M_root: SiW-test", d)
    d = re.sub(r"train_dataset: \[.*?\]", "train_dataset: [O]", d)
    d = re.sub(r"num_steps: \d+", f"num_steps: {steps}", d)
    d = re.sub(r"val_steps: \d+", f"val_steps: {val}", d)
    d = re.sub(r"log_steps: \d+", "log_steps: 100", d)
    os.makedirs(os.path.join(code, "config/ocim"), exist_ok=True)
    open(os.path.join(code, "config/ocim/data_pilot.yml"), "w", encoding="utf-8").write(d)
    m = open(os.path.join(code, "config_template/ocim/model_fsl.yml"), encoding="utf-8").read()
    m = m.replace("backend: nccl", "backend: gloo")
    m = re.sub(r'file: ".*?"', 'file: "./config/ocim/data_pilot.yml"', m)
    m = re.sub(r"id: \S+", f"id: {run_id}", m)
    m = m.replace("  train_batch_size: 10\n", "  train_batch_size: 10\n  num_workers: 0\n")
    open(os.path.join(code, "config/ocim/model_pilot.yml"), "w", encoding="utf-8").write(m)
    for f in ("dataset/ocim.py", "dataset/abstract_dataset.py"):
        p = os.path.join(code, f)
        s = open(p, encoding="utf-8").read()
        open(p, "w", encoding="utf-8").write(re.sub(r"seed=\d+", f"seed={seed}", s))


def main(a):
    res_path = os.path.join(a.work, "pilot_results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else []
    done = {(r["fold"], r["variant"], r["seed"]) for r in results}
    for seed in [int(s) for s in a.seeds.split(",")]:
        for fold in a.folds.split(","):
            for v in a.variants.split(","):
                if (fold, v, seed) in done:
                    continue
                code = os.path.join(a.work, f"UD_{v}")
                run_id = f"{v}_{fold}_s{seed}"
                fold_root = os.path.join(a.work, f"Siw-MV2_fold_{fold}").replace("\\", "/")
                write_configs(code, fold_root, run_id, a.steps, a.val, seed)
                t = time.time()
                with open(os.path.join(a.work, f"log_{run_id}.txt"), "w") as log:
                    rc = subprocess.run([sys.executable, "main.py", "--config", "config/ocim/model_pilot.yml", "--engine", "OCIM", "--offline"],
                                        cwd=code, env={**os.environ, **ENV, "PYTHONHASHSEED": str(seed)}, stdout=log, stderr=subprocess.STDOUT).returncode
                rec = os.path.join(code, "runs", "FSL", run_id, "records.txt")
                txt = open(rec, encoding="utf-8").read() if os.path.exists(rec) else ""
                ev = {int(s): dict(step=int(s), eer=float(e), hter=float(h), auc=float(u)) for s, e, h, _, u in EVAL.findall(txt)}
                ev = [ev[k] for k in sorted(ev)]
                r = {"fold": fold, "variant": v, "seed": seed, "rc": rc, "minutes": round((time.time() - t) / 60, 1), "evals": ev}
                if ev:
                    r["final"] = ev[-1]
                    r["best_by_code_rule"] = max(ev, key=lambda e: e["auc"] - e["hter"])
                results.append(r)
                json.dump(results, open(res_path, "w"), indent=1)
                print(run_id, "rc", rc, "min", r["minutes"], "final", r.get("final"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--folds", default="Replay,Paper,Mannequin")
    ap.add_argument("--variants", default="V0,V1,V2,V3")
    ap.add_argument("--seeds", default="2022")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--val", type=int, default=250)
    main(ap.parse_args())
