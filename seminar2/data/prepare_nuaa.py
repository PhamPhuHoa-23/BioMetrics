"""Convert the open NUAA Photograph Imposter Database (Detectedface version) into
the on-disk format read by UniDefense/dataset/ocim.py.

NUAA is the only openly downloadable FAS set small enough for this kit (no signed
agreement; research use only; its download link must not be redistributed, so
it is not stored in this repository). It is a stand-in for pipeline validation
and a first real-face result, not a replacement for OCIM.

The OCIM loader identifies each dataset by a fixed root name, so the official
NUAA splits are placed in two slots:
  slot O (root "Oulu_NPU")  <- NUAA official TRAINING split (client_train + imposter_train)
  slot M (root "MSU-MFSD")  <- NUAA official TEST split     (client_test + imposter_test)
Configs then use train_dataset [O] and test_dataset [M]. Nothing else from OULU or MSU is involved.
Each image is stored as its own one-frame "video", because the engine averages scores per video
folder before computing metrics; this keeps the metrics per image, as is standard for NUAA.

  python prepare_nuaa.py --src /path/Detectedface --root /path/out
"""
import argparse
import os

import cv2
import lmdb
import torch

SLOTS = {"train": "Oulu_NPU", "test": "MSU-MFSD"}


def read_list(path):
    with open(path, encoding="latin-1") as f:
        return [l.split()[0].replace("\\", "/") for l in f if l.strip()]


def main(a):
    for split, xroot in SLOTS.items():
        os.makedirs(os.path.join(a.root, xroot, "lists"), exist_ok=True)
        os.makedirs(os.path.join(a.root, "lmdb", xroot), exist_ok=True)
        env = lmdb.open(os.path.join(a.root, "lmdb", xroot), map_size=2 ** 34)
        with env.begin(write=True) as txn:
            for label, (name, sub) in enumerate((("client", "ClientFace"), ("imposter", "ImposterFace"))):
                rels = read_list(os.path.join(a.src, f"{name}_{split}_face.txt"))
                lines, missing = [], 0
                for rel in rels:
                    p = os.path.join(a.src, sub, rel)
                    img = cv2.imread(p)
                    if img is None:
                        missing += 1
                        continue
                    subj, fn = rel.split("/")
                    # one "video" per image: the engine averages scores per video folder, and NUAA is
                    # evaluated per image, so each image gets its own folder
                    key = f"{xroot}/{name}_{os.path.splitext(fn)[0]}/0000.jpg"
                    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    txn.put(key.replace(xroot, xroot + "_crop", 1).encode(), buf.tobytes())
                    h, w = img.shape[:2]
                    lines.append(f"{key} {label} 0 0 {w} {h}")
                fname = "real_5points.pickle" if label == 0 else "fake_5points.pickle"
                torch.save(lines, os.path.join(a.root, xroot, "lists", fname))
                print(f"NUAA {split} {name}: {len(lines)} images, missing {missing}")
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--root", required=True)
    main(ap.parse_args())
