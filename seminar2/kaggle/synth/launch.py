"""DRAFT, NOT EXECUTED (2026-12-17): long runs wait for the team leader's go (seminar2/TASKS.md),
and the PLAN below predates TASKS.md (which drops fsl_core from the main plan and gives E1 to
Minh on fsl_official + erm). Edit PLAN to the agreed runs before using it.

Launch the end-of-term SynthASpoof waves (E1, E2, E3, S) on Kaggle T4.

Steps (each idempotent; re-running skips what is already done):
  1. `boxes`  : upload the one MTCNN box file as a private dataset <owner>/bm-fin-synth-boxes on
                every owner account in PLAN (a private kernel output is readable only by its owner).
  2. `push`   : build each kernel from the committed code (build.py) and push it as its account;
                append the kernel to campaign_20261217.tsv (read by poll_and_pull.py).

  python seminar2/kaggle/synth/launch.py boxes --boxes-file D:/tmp/bm-fin-pull/bm-fin-boxes/synthaspoof_mtcnn_boxes.json.gz
  python seminar2/kaggle/synth/launch.py push --nuaa-id-file <file outside the repo> [--only SLUG ...]

Sizing (from the probe kernel boymagic/bm-fin-probe, see seminar2/results/synthaspoof_final_20261217/probe/):
two runs per kernel, one per T4 of the 2xT4 machine, 2 DataLoader workers each.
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

# (label, owner, slug, wave, [(model, seed), ...]); two runs per kernel -> one per T4.
PLAN: list[tuple[str, str, str, str, list[tuple[str, int]]]] = [
    ("trunkdabest", "trunkdabest", "bm-fin-e1-erm-fslcore-2022", "E1", [("erm", 2022), ("fsl_core", 2022)]),
    ("trunkdabest", "trunkdabest", "bm-fin-e1-erm-fslcore-2023", "E1", [("erm", 2023), ("fsl_core", 2023)]),
    ("hunhtrungkit", "hunhtrungkit", "bm-fin-e1-erm-fslcore-2024", "E1", [("erm", 2024), ("fsl_core", 2024)]),
    ("hunhtrungkit", "hunhtrungkit", "bm-fin-e1e2-official-abl-2022", "E1+E2", [("fsl_official", 2022), ("fsl_ablation_base", 2022)]),
    ("tnkiet", "tnkiet", "bm-fin-e2-abl-2023-2024", "E2", [("fsl_ablation_base", 2023), ("fsl_ablation_base", 2024)]),
    ("tnkiet", "tnkiet", "bm-fin-e3-improved-2022-2023", "E3", [("fsl_improved", 2022), ("fsl_improved", 2023)]),
    ("acc5", "daosyduyminh", "bm-fin-e3s-improved2024-chroma", "E3+S", [("fsl_improved", 2024), ("fsl_chroma", 2022)]),
    ("acc5", "daosyduyminh", "bm-fin-s-ampmix-cdc-2022", "S", [("fsl_ampmix", 2022), ("fsl_cdc", 2022)]),
    ("chunaiu", "chunaiu", "bm-fin-s-ibnsam-patchspec-2022", "S", [("fsl_ibn_sam", 2022), ("fsl_patchspec", 2022)]),
]


def out_text(r) -> str:
    return "\n".join(t for t in (r.stdout + r.stderr).splitlines() if "outdated" not in t).strip()


def upload_boxes(boxes_file: Path, stage: Path) -> None:
    owners = sorted({(lbl, own) for lbl, own, *_ in PLAN})
    for label, owner in owners:
        chk = kaggle(label, "datasets", "files", f"{owner}/{BOXES_SLUG}", timeout=120)
        if "synthaspoof_mtcnn_boxes.json.gz" in chk.stdout:
            print(f"{owner}: boxes dataset present")
            continue
        d = stage / f"boxes_{owner}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        shutil.copy2(boxes_file, d / boxes_file.name)
        (d / "dataset-metadata.json").write_text(json.dumps({
            "title": BOXES_SLUG, "id": f"{owner}/{BOXES_SLUG}",
            "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}), encoding="utf-8")
        r = kaggle(label, "datasets", "create", "-p", str(d), "-q", timeout=900)
        print(f"{owner}: create -> {out_text(r)[-200:]}")
    time.sleep(30)
    for label, owner in owners:
        chk = kaggle(label, "datasets", "files", f"{owner}/{BOXES_SLUG}", timeout=120)
        print(f"{owner}: files -> {out_text(chk)[-200:]}")


def push(nuaa_id: str | None, only: list[str] | None, par: int, workers: int, stage: Path) -> None:
    done = {line.split("\t")[2] for line in CAMPAIGN.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#")} if CAMPAIGN.exists() else set()
    for label, owner, slug, wave, runs in PLAN:
        if (only and slug not in only) or slug in done:
            continue
        d = build("train", owner, slug, runs=runs, boxes_dataset=f"{owner}/{BOXES_SLUG}", nuaa_id=nuaa_id,
                  par=par, workers=workers, steps=4000, deadline_h=11.0, stage_root=stage)
        r = kaggle(label, "kernels", "push", "-p", str(d), timeout=300)
        msg = out_text(r)
        print(f"{label:13} {slug:40} -> {msg[-160:]}")
        if "successfully pushed" in msg:
            with CAMPAIGN.open("a", encoding="utf-8") as fh:
                fh.write("\t".join([label, owner, slug, wave, ",".join(f"{m}:{s}" for m, s in runs)]) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["boxes", "push"])
    ap.add_argument("--boxes-file", type=Path)
    ap.add_argument("--nuaa-id-file")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--par", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stage", type=Path, default=Path("D:/tmp/bm-fin-stage"))
    a = ap.parse_args()
    if a.cmd == "boxes":
        upload_boxes(a.boxes_file, a.stage)
    else:
        push(read_nuaa_id(a.nuaa_id_file), a.only, a.par, a.workers, a.stage)


if __name__ == "__main__":
    main()
