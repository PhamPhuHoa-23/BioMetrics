"""Leave-one-attack-type-out folds from the SiW-Mv2 lmdb of the UniAttack release (cross-spoof pilot).

SiW-Mv2 has 14 spoof types in the frame paths ('SiW-Mv2/Spoof/<Type>/<video>/<frame>.jpg'). This script
  1. samples frames per type from the official train and test lists and stores them in two shared lmdb environments
     <shared>/lmdb/SiW-train and <shared>/lmdb/SiW-test (cropped faces, key '<path>_crop.jpg'),
  2. for each held-out type T writes an OCIM-format dataset root <out>/Siw-MV2_fold_<T>/ whose
        slot SiW-train: real = live train frames, fake = train frames of all types except T
        slot SiW-test : real = live test frames,  fake = test frames of type T
     with lists "path label 0 0 w h" and directory junctions lmdb/SiW-train, lmdb/SiW-test pointing at the shared lmdbs.
The root folder name must contain 'Siw-MV2' (abstract_dataset.py picks its SiW key convention from the root path).

  python prepare_siw_types.py --src <dir with lmdb/ and lists/ of SiW-Mv2> --out <dir> --folds Replay,Paper,Mannequin
"""
import argparse
import collections
import json
import os
import random
import subprocess

import cv2
import lmdb
import numpy as np
import torch


def sample_frames(frames, n, rng):
    frames = list(frames)
    rng.shuffle(frames)
    return sorted(frames[:n])


def main(a):
    rng = random.Random(a.seed)
    shared = os.path.join(a.out, "Siw-MV2_shared")
    env = lmdb.open(os.path.join(a.src, "lmdb", "SiW-Mv2"), readonly=True, lock=False, readahead=False, max_readers=8)
    index = {"train": {}, "test": {}}
    with env.begin() as txn:
        for split, n_type, n_live in (("train", a.per_type_train, a.live_train), ("test", a.per_type_test, a.live_test)):
            os.makedirs(os.path.join(shared, "lmdb", f"SiW-{split}"), exist_ok=True)
            out = lmdb.open(os.path.join(shared, "lmdb", f"SiW-{split}"), map_size=2 ** 33)
            live = torch.load(os.path.join(a.src, "lists", f"{split}list_live.pickle"), weights_only=False)
            spoof = torch.load(os.path.join(a.src, "lists", f"{split}list_all.pickle"), weights_only=False)
            by_type = collections.defaultdict(list)
            for p in spoof:
                by_type[p.split("/")[2]].append(p)
            groups = {"live": sample_frames(live, n_live, rng)}
            for t, fr in by_type.items():
                groups[t] = sample_frames(fr, n_type, rng)
            with out.begin(write=True) as wtxn:
                for g, frames in groups.items():
                    lines = []
                    for path in frames:
                        key = path.replace(".jpg", "_crop.jpg")
                        buf = txn.get(key.encode())
                        if buf is None:
                            continue
                        img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                        h, w = img.shape[:2]
                        wtxn.put(key.encode(), bytes(buf))
                        lines.append(f"{path} {0 if g == 'live' else 1} 0 0 {w} {h}")
                    index[split][g] = lines
                    print(f"{split:5s} {g:26s} {len(lines):5d} frames", flush=True)
            out.close()
    json.dump({s: {g: len(v) for g, v in d.items()} for s, d in index.items()}, open(os.path.join(shared, "counts.json"), "w"), indent=1)

    for t in a.folds.split(","):
        root = os.path.join(a.out, f"Siw-MV2_fold_{t}")
        for slot, split in (("SiW-train", "train"), ("SiW-test", "test")):
            os.makedirs(os.path.join(root, slot, "lists"), exist_ok=True)
            os.makedirs(os.path.join(root, "lmdb"), exist_ok=True)
            link, target = os.path.join(root, "lmdb", slot), os.path.join(shared, "lmdb", f"SiW-{split}")
            if not os.path.exists(link):
                subprocess.run(["cmd", "/c", "mklink", "/J", link.replace("/", "\\"), target.replace("/", "\\")], check=True, capture_output=True)
            idx = index[split]
            real = idx["live"]
            fake = [l for g, ls in idx.items() if g != "live" and ((g == t) if split == "test" else (g != t)) for l in ls]
            torch.save(real, os.path.join(root, slot, "lists", "real_5points.pickle"))
            torch.save(fake, os.path.join(root, slot, "lists", "fake_5points.pickle"))
            print(f"fold {t:12s} {slot}: real {len(real)}, fake {len(fake)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", default="Replay,Paper,Mannequin")
    ap.add_argument("--per-type-train", type=int, default=250)
    ap.add_argument("--per-type-test", type=int, default=250)
    ap.add_argument("--live-train", type=int, default=1500)
    ap.add_argument("--live-test", type=int, default=800)
    ap.add_argument("--seed", type=int, default=2022)
    main(ap.parse_args())
