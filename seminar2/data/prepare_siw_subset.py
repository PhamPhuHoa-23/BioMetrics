"""Build a small OCIM-format dataset from the SiW-Mv2 lmdb of the UniAttack release.

SiW-Mv2 ships as <src>/lmdb/SiW-Mv2/data.mdb (cropped faces, key '<frame path>_crop.jpg') and frame lists
<src>/lists/{train,val,test}list_{live,all}.pickle ('all' = spoof frames). UniDefense's OCIM loader wants, per dataset slot,
<root>/<slot>/lists/{real,fake}_5points.pickle with lines "path label x y w h" and <root>/lmdb/<slot>/ with the same keys.

Two slots are written so the FSL model can be trained on one slot and tested on the other:
  slot SiW-Mv2-train  <- subsample of the official TRAIN split
  slot SiW-Mv2-test   <- subsample of the official TEST split
(real = class 0, spoof = class 1). The data root folder must contain the text "Siw-MV2": abstract_dataset.py selects its
SiW key convention by looking for that string in the root path.

  python prepare_siw_subset.py --src <dir with lmdb/ and lists/ of SiW-Mv2> --root <out>/Siw-MV2_data --n-train 1500 --n-test 800
"""
import argparse
import os
import random

import cv2
import lmdb
import numpy as np
import torch


def pick(items, n, rng):
    items = list(items)
    rng.shuffle(items)
    return items[:n]


def main(a):
    rng = random.Random(a.seed)
    env = lmdb.open(os.path.join(a.src, "lmdb", "SiW-Mv2"), readonly=True, lock=False, readahead=False, max_readers=8)
    plan = {"SiW-Mv2-train": ("train", a.n_train), "SiW-Mv2-test": ("test", a.n_test)}
    with env.begin() as txn:
        sample_key = next(iter(txn.cursor().iternext(values=False))).decode()
        print("first lmdb key:", sample_key)
        for slot, (split, n) in plan.items():
            os.makedirs(os.path.join(a.root, slot, "lists"), exist_ok=True)
            os.makedirs(os.path.join(a.root, "lmdb", slot), exist_ok=True)
            out = lmdb.open(os.path.join(a.root, "lmdb", slot), map_size=2 ** 32)
            with out.begin(write=True) as wtxn:
                for label, fname in ((0, f"{split}list_live.pickle"), (1, f"{split}list_all.pickle")):
                    frames = torch.load(os.path.join(a.src, "lists", fname), weights_only=False)
                    chosen, lines, miss = pick(frames, n, rng), [], 0
                    for path in sorted(chosen):
                        key = path.replace(".jpg", "_crop.jpg")
                        buf = txn.get(key.encode())
                        if buf is None:
                            miss += 1
                            continue
                        img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                        h, w = img.shape[:2]
                        wtxn.put(key.encode(), bytes(buf))
                        lines.append(f"{path} {label} 0 0 {w} {h}")
                    torch.save(lines, os.path.join(a.root, slot, "lists", "real_5points.pickle" if label == 0 else "fake_5points.pickle"))
                    print(f"{slot}: {'real' if label == 0 else 'spoof'} frames {len(lines)}  (missing keys {miss})", flush=True)
            out.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--n-train", type=int, default=1500, help="frames per class from the official train split")
    ap.add_argument("--n-test", type=int, default=800, help="frames per class from the official test split")
    ap.add_argument("--seed", type=int, default=2022)
    main(ap.parse_args())
