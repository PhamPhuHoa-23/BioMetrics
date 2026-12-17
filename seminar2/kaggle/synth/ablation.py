"""Official-code FSL ablation (task K2): build, smoke and (after the leader's go) launch.

Configs (Table 4 of Cao & Ma, WACV 2025), all `--model fsl_official`, same split / steps / boxes:
  full   (no flag)            full FSL, Kiet's own control (TASKS.md v2, K3)
  nolf   --lambda-lf 0        no frequency reconstruction loss
  notri  --lambda-triplet 0   no triplet loss
  nodfm  --disable-dfm        DFM never masks          (seminar2/lanes/kiet/patches/ablation_switches.py)
  nosim  --disable-sim        SIM identity on F'       (seminar2/lanes/kiet/patches/ablation_switches.py)
Since TASKS.md v2 the control `full` is run inside this lane (no dependency on Minh's E1).

  # 1. smoke: one 200-step run per config, one kernel on boymagic (boxes from its own kernel output)
  python seminar2/kaggle/synth/ablation.py smoke --nuaa-id-file <file outside the repo>
  # 2. long runs (15 = 5 configs x 3 seeds, 9 kernels), ONLY after the team leader confirms:
  python seminar2/kaggle/synth/ablation.py boxes --boxes-file <synthaspoof_mtcnn_boxes.json.gz>
  python seminar2/kaggle/synth/ablation.py launch --nuaa-id-file <file outside the repo>
Both push commands append to campaign_20261217.tsv, which poll_and_pull.py reads.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/.claude/skills/kaggle-research"))
from kaggle_acc import kaggle  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from build import build, read_nuaa_id  # noqa: E402

CAMPAIGN = Path(__file__).with_name("campaign_20261217.tsv")
BOXES_SLUG = "bm-fin-synth-boxes"
CONFIGS = {
    "full": "",
    "nolf": "--lambda-lf 0",
    "notri": "--lambda-triplet 0",
    "nodfm": "--disable-dfm",
    "nosim": "--disable-sim",
}
SEEDS = (2022, 2023, 2024)
SMOKE_EXTRA = "--max-dev-samples 400 --max-test-samples 1000 --val-every 100 --log-every 20 --crossdata-limit 40"

# long runs: two runs per kernel (one per T4); (label, owner, slug, [(config, seed), (config, seed)])
# at most 2 GPU kernels per account at once, so each account gets 2 kernels
LONG_PLAN = [
    ("hunhtrungkit", "hunhtrungkit", "bm-fin-k2-full-nolf-2022", [("full", 2022), ("nolf", 2022)]),
    ("hunhtrungkit", "hunhtrungkit", "bm-fin-k2-notri-nodfm-2022", [("notri", 2022), ("nodfm", 2022)]),
    ("tnkiet", "tnkiet", "bm-fin-k2-full-nolf-2023", [("full", 2023), ("nolf", 2023)]),
    ("tnkiet", "tnkiet", "bm-fin-k2-notri-nodfm-2023", [("notri", 2023), ("nodfm", 2023)]),
    ("trunkdabest", "trunkdabest", "bm-fin-k2-full-nolf-2024", [("full", 2024), ("nolf", 2024)]),
    ("trunkdabest", "trunkdabest", "bm-fin-k2-notri-nodfm-2024", [("notri", 2024), ("nodfm", 2024)]),
    ("chunaiu", "chunaiu", "bm-fin-k2-nosim-2022-2023", [("nosim", 2022), ("nosim", 2023)]),
    ("acc3", "trngthtnhi", "bm-fin-k2-nosim-2024", [("nosim", 2024)]),
]


def run_spec(cfg: str, seed: int, extra: str = "") -> list:
    tag = f"fsl_official_{cfg}"
    return ["fsl_official", seed, f"{CONFIGS[cfg]} --run-tag {tag} {extra}".strip(), tag]


def out_text(r) -> str:
    return "\n".join(t for t in (r.stdout + r.stderr).splitlines() if "outdated" not in t).strip()


def push(label: str, owner: str, slug: str, wave: str, runs: list, **kw) -> None:
    d = build("train", owner, slug, runs=runs, **kw)
    r = kaggle(label, "kernels", "push", "-p", str(d), timeout=300)
    msg = out_text(r)
    print(f"{label:13} {slug:40} -> {msg[-160:]}")
    if "successfully pushed" in msg:
        with CAMPAIGN.open("a", encoding="utf-8") as fh:
            fh.write("\t".join([label, owner, slug, wave, ",".join(f"{x[3]}:{x[1]}" for x in runs)]) + "\n")


def upload_boxes(boxes_file: Path, stage: Path) -> None:
    for label, owner in sorted({(lbl, own) for lbl, own, *_ in LONG_PLAN}):
        chk = kaggle(label, "datasets", "files", f"{owner}/{BOXES_SLUG}", timeout=120)
        if boxes_file.name in chk.stdout:
            print(f"{owner}: boxes dataset present")
            continue
        d = stage / f"boxes_{owner}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        shutil.copy2(boxes_file, d / boxes_file.name)
        (d / "dataset-metadata.json").write_text(json.dumps({
            "title": BOXES_SLUG, "id": f"{owner}/{BOXES_SLUG}", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}),
            encoding="utf-8")
        print(f"{owner}: create -> {out_text(kaggle(label, 'datasets', 'create', '-p', str(d), '-q', timeout=900))[-200:]}")
    time.sleep(60)
    for label, owner in sorted({(lbl, own) for lbl, own, *_ in LONG_PLAN}):
        print(f"{owner}: files -> {out_text(kaggle(label, 'datasets', 'files', f'{owner}/{BOXES_SLUG}', timeout=120))[-200:]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "boxes", "launch"])
    ap.add_argument("--nuaa-id-file")
    ap.add_argument("--boxes-file", type=Path)
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--stage", type=Path, default=Path("D:/tmp/bm-fin-stage"))
    ap.add_argument("--dry", action="store_true", help="build only, do not push")
    a = ap.parse_args()
    nid = read_nuaa_id(a.nuaa_id_file)
    if a.cmd == "boxes":
        upload_boxes(a.boxes_file, a.stage)
        return
    if a.cmd == "smoke":
        runs = [run_spec(c, 2022, SMOKE_EXTRA) for c in CONFIGS]
        kw = dict(rev=a.rev, boxes_dataset="kernel:boymagic/bm-fin-boxes", nuaa_id=nid, par=2, workers=4,
                  steps=200, deadline_h=4.0, stage_root=a.stage)
        if a.dry:
            print("built", build("train", "boymagic", "bm-fin-k2-smoke", runs=runs, **kw))
        else:
            push("acc2", "boymagic", "bm-fin-k2-smoke", "K2-smoke", runs, **kw)
        return
    for label, owner, slug, pairs in LONG_PLAN:
        runs = [run_spec(c, s) for c, s in pairs]
        kw = dict(rev=a.rev, boxes_dataset=f"{owner}/{BOXES_SLUG}", nuaa_id=nid, par=2, workers=4,
                  steps=4000, deadline_h=11.0, stage_root=a.stage)
        if a.dry:
            print("built", build("train", owner, slug, runs=runs, **kw))
        else:
            push(label, owner, slug, "K2", runs, **kw)


if __name__ == "__main__":
    main()
