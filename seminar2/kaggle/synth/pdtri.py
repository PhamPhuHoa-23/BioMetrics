"""Pseudo-domain asymmetric triplet proposal (`--pseudo-domain-triplet`, seminar2/lanes/kiet/bonus/pseudo_domain/pseudo_domain.py, run through the lane-local train_pd.py).

  # smoke (200 steps, 2x T4): the proposal and an fsl_official control, same seed / split / boxes
  python seminar2/kaggle/synth/pdtri.py smoke --nuaa-id-file seminar2/data/.nuaa_drive_id
  # long runs (3 seeds, 4,000 steps), ONLY after the team leader confirms the proposal:
  python seminar2/kaggle/synth/pdtri.py launch --nuaa-id-file seminar2/data/.nuaa_drive_id [--dry]
Reference: under TASKS.md v2 Kiet's lane has its own full fsl_official control (K3), seeds 2022-2024.
Both push commands append to campaign_20261217.tsv, which poll_and_pull.py reads.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ablation import SMOKE_EXTRA, push  # noqa: E402
from build import build, read_nuaa_id  # noqa: E402

TAG = "fsl_official_pdtri"
TRAIN_SCRIPT = "seminar2/lanes/kiet/bonus/pseudo_domain/train_pd.py"
FLAG = "--pseudo-domain-triplet"
SEEDS = (2022, 2023, 2024)
LABEL, OWNER = "acc2", "boymagic"  # owns the MTCNN boxes kernel output boymagic/bm-fin-boxes
BOXES = "kernel:boymagic/bm-fin-boxes"
# long runs: two runs per kernel (one per T4)
LONG_PLAN = [("bm-fin-pdtri-2022-2023", (2022, 2023)), ("bm-fin-pdtri-2024", (2024,))]


def spec(seed: int, extra: str = "") -> list:
    return ["fsl_official", seed, f"{FLAG} --run-tag {TAG} {extra}".strip(), TAG]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "launch"])
    ap.add_argument("--nuaa-id-file")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--stage", type=Path, default=Path("D:/tmp/bm-fin-stage"))
    ap.add_argument("--dry", action="store_true", help="build only, do not push")
    a = ap.parse_args()
    nid = read_nuaa_id(a.nuaa_id_file)
    if a.cmd == "smoke":
        # control: plain fsl_official, same seed and smoke settings (gives the s/step overhead and the
        # FSL triplet trajectory side by side); smoke numbers are not results
        runs = [spec(2022, SMOKE_EXTRA), ["fsl_official", 2022, f"--run-tag fsl_official_ctrl {SMOKE_EXTRA}", "fsl_official_ctrl"]]
        plan = [("bm-fin-pdtri-smoke", runs, 200, 4.0, "PD-smoke")]
    else:
        plan = [(slug, [spec(s) for s in seeds], 4000, 11.0, "PD") for slug, seeds in LONG_PLAN]
    for slug, runs, steps, dl, wave in plan:
        kw = dict(rev=a.rev, boxes_dataset=BOXES, nuaa_id=nid, par=2, workers=4, steps=steps, deadline_h=dl,
                  stage_root=a.stage, train_script=TRAIN_SCRIPT)
        if a.dry:
            print("built", build("train", OWNER, slug, runs=runs, **kw))
        else:
            push(LABEL, OWNER, slug, wave, runs, **kw)


if __name__ == "__main__":
    main()
