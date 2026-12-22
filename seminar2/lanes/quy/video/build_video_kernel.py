"""Build a video kernel: kernel_common.py + the task script in one file, NUAA_ID prepended (never committed).

  python build_video_kernel.py --task pick   --owner nguyenlamphuquy   # CPU: choose scene-5 samples
  python build_video_kernel.py --task smoke  --owner nguyenlamphuquy --lane --extra-file SAMPLES=pick/samples.json  # CPU dry run
  python build_video_kernel.py --task record --owner nguyenlamphuquy --extra-file SAMPLES=pick/samples.json  # T4: record
Stage folders go to ~/working_space/.work/biometrics/stage_video_<task> (outside the repository).
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CROSS = ["tapakah68/anti-spoofing", "trainingdatapro/anti-spoofing-live", "tapakah68/monitors-replay-attacks-dataset",
         "axondata/liveness-detection-real-and-display-attacks-5k", "axondata/3d-mannequin-dataset-for-liveness-detection"]
TASKS = {
    "pick": {"script": "pick_samples.py", "slug": "bm-quy-video-pick", "gpu": False, "cross": False, "synth": False},
    "record": {"script": "record.py", "slug": "bm-quy-video-record", "gpu": True, "cross": True, "synth": True},
    "smoke": {"script": "record.py", "slug": "bm-quy-video-smoke", "gpu": False, "cross": False, "synth": False,
              "pre": "SMOKE = True\n"},
}

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=TASKS, required=True)
ap.add_argument("--owner", required=True)
ap.add_argument("--extra-file", action="append", default=[], help="file prepended as a Python literal, NAME=path")
ap.add_argument("--lane", action="store_true",
                help="draft only: embed the lane's .py/.md/.json files as LANE (before the lane is committed)")
a = ap.parse_args()
t = TASKS[a.task]
nid = open(os.path.join(REPO, "seminar2", "data", ".nuaa_drive_id")).read().strip()
stage = os.path.expanduser(f"~/working_space/.work/biometrics/stage_video_{a.task}")
os.makedirs(stage, exist_ok=True)
head = f"NUAA_ID = {nid!r}\n"
head += t.get("pre", "")
for spec in a.extra_file:
    name, path = spec.split("=", 1)
    head += f"{name} = {open(path).read()!r}\n"
if a.lane:
    lane_root = os.path.dirname(HERE)
    lane = {}
    for d, _, fs in os.walk(lane_root):
        for f in fs:
            if f.endswith((".py", ".md", ".json")) and f != "pick_log.json":
                full = os.path.join(d, f)
                lane[os.path.relpath(full, REPO)] = open(full, encoding="utf-8").read()
    head += f"LANE = {lane!r}\n"
    print("lane files:", len(lane))
src = head + open(os.path.join(HERE, "kernel_common.py")).read() + "\n\n" + open(os.path.join(HERE, t["script"])).read()
open(os.path.join(stage, "kernel.py"), "w").write(src)
meta = {"id": f"{a.owner}/{t['slug']}", "title": t["slug"], "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": t["gpu"], "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [f"{a.owner}/bm-quy-repo-bundle", f"{a.owner}/bm-quy-nuaa-ckpt"] + (CROSS if t["cross"] else []),
        "kernel_sources": [f"{a.owner}/bm-synthaspoof-fetch"] if t["synth"] else [], "competition_sources": []}
if t["gpu"]:
    meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(stage, "kernel-metadata.json"), "w"), indent=1)
print("built", stage, meta["id"])
