"""Build the Kaggle kernel for Q1 or Q3 (CPU, internet on, private).

The NUAA Drive id is read from seminar2/data/.nuaa_drive_id (gitignored) and prepended to the script at
build time, so it never enters the repository. The stage folder is written outside the repository.

  python build_kernel.py --task q1 --owner nguyenlamphuquy --stage ~/working_space/.work/biometrics/stage_q1
  python build_kernel.py --task q3 --owner nguyenlamphuquy --stage ~/working_space/.work/biometrics/stage_q3
Q3 also mounts the private dataset <owner>/bm-quy-nuaa-ckpt (v2_fsl_final_s2022.bin, v2_erm_final_s2022.bin from
Release checkpoints-nuaa-20261113, SHA-256 checked against its SHA256SUMS.txt before upload).
  kaggle kernels push -p <stage>
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TASKS = {"q1": ("check_nuaa_overlap.py", "bm-quy-q1-nuaa-overlap", []),
         "q3": ("sim_batch_dependence.py", "bm-quy-q3-sim-batch", ["bm-quy-nuaa-ckpt"])}

ap = argparse.ArgumentParser()
ap.add_argument("--owner", required=True)
ap.add_argument("--task", choices=TASKS, required=True)
ap.add_argument("--slug")
ap.add_argument("--stage", required=True)
a = ap.parse_args()
script, slug, datasets = TASKS[a.task]
a.slug = a.slug or slug

nid = open(os.path.join(REPO, "seminar2", "data", ".nuaa_drive_id")).read().strip()
stage = os.path.expanduser(a.stage)
os.makedirs(stage, exist_ok=True)
src = open(os.path.join(HERE, script)).read()
with open(os.path.join(stage, "kernel.py"), "w") as f:
    f.write(f"NUAA_ID = {nid!r}\n" + src)
meta = {"id": f"{a.owner}/{a.slug}", "title": a.slug, "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [f"{a.owner}/{d}" for d in datasets], "competition_sources": [], "kernel_sources": []}
with open(os.path.join(stage, "kernel-metadata.json"), "w") as f:
    json.dump(meta, f, indent=1)
print("built", stage, meta["id"])
