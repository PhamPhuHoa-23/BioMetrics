"""Convert the licensed OCIM datasets into the format UniDefense reads.

Follows the paper's supplementary: MTCNN face detection, then a conservative
crop that enlarges the face box by 1.3 around its centre. Run on a GPU/CPU
machine with the raw datasets, never on the Mac.

  python prepare_ocim.py --dataset O --src /data/raw/Oulu_NPU --root /data/ocim [--every 5]

Label rules (check them against each dataset's README before trusting a run):
  O  OULU-NPU      video name Phone_Session_User_File; File == 1 is real, 2-5 attacks
  C  CASIA-FASD    1.avi, 2.avi, HR_1.avi are real; others attacks
  I  Replay-Attack path contains /real/ ; /attack/ is spoof (enroll/ is skipped)
  M  MSU-MFSD      path contains /real/ ; /attack/ is spoof
Every video in the source tree is used, as in the OCIM leave-one-out protocol.
"""
import argparse
import os
import re

import cv2
import lmdb
import torch

ROOTS = {"O": "Oulu_NPU", "C": "CASIA_database", "I": "replayattack", "M": "MSU-MFSD"}
VIDEO = re.compile(r"\.(avi|mov|mp4)$", re.I)


def label_of(ds, rel):
    name = os.path.splitext(os.path.basename(rel))[0]
    low = rel.lower()
    if ds == "O":
        return 0 if name.split("_")[-1] == "1" else 1
    if ds == "C":
        return 0 if name in ("1", "2", "HR_1") else 1
    if "enroll" in low:
        return None
    if "/real/" in low or low.startswith("real/"):
        return 0
    if "/attack/" in low or low.startswith("attack/"):
        return 1
    return None


def crop_face(det, frame, scale=1.3):
    boxes, _ = det.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if boxes is None:
        return None
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    cx, cy, s = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * scale / 2
    h, w = frame.shape[:2]
    a, b = int(max(0, cx - s)), int(max(0, cy - s))
    c, d = int(min(w, cx + s)), int(min(h, cy + s))
    return frame[b:d, a:c] if c > a and d > b else None


def main(a):
    from facenet_pytorch import MTCNN
    det = MTCNN(keep_all=True, device="cuda" if torch.cuda.is_available() else "cpu")
    xroot = ROOTS[a.dataset]
    os.makedirs(os.path.join(a.root, xroot, "lists"), exist_ok=True)
    os.makedirs(os.path.join(a.root, "lmdb", xroot), exist_ok=True)
    env = lmdb.open(os.path.join(a.root, "lmdb", xroot), map_size=2 ** 40)
    lists = {0: [], 1: []}
    skipped = 0
    n_videos, unlabeled = {0: 0, 1: 0}, []
    with env.begin(write=True) as txn:
        for dirpath, _, files in os.walk(a.src):
            for fn in sorted(files):
                if not VIDEO.search(fn):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, fn), a.src)
                lab = label_of(a.dataset, rel)
                if lab is None:
                    unlabeled.append(rel)
                    continue
                n_videos[lab] += 1
                cap = cv2.VideoCapture(os.path.join(dirpath, fn))
                k = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if k % a.every == 0:
                        face = crop_face(det, frame)
                        if face is None:
                            skipped += 1
                        else:
                            key = f"{xroot}/{os.path.splitext(rel)[0]}/{k:04d}.jpg"
                            ok2, buf = cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, 95])
                            txn.put(key.replace(xroot, xroot + "_crop", 1).encode(), buf.tobytes())
                            h, w = face.shape[:2]
                            lists[lab].append(f"{key} {lab} 0 0 {w} {h}")
                    k += 1
                cap.release()
    env.close()
    print(f"videos: real {n_videos[0]}, attack {n_videos[1]}, skipped by label rules {len(unlabeled)}")
    if unlabeled:
        print("first skipped:", unlabeled[:10])
    assert n_videos[0] and n_videos[1], "a class has no video: check the label rules against this dataset's file names"
    torch.save(lists[0], os.path.join(a.root, xroot, "lists", "real_5points.pickle"))
    torch.save(lists[1], os.path.join(a.root, xroot, "lists", "fake_5points.pickle"))
    print(f"{xroot}: real frames {len(lists[0])}, spoof frames {len(lists[1])}, frames without a face {skipped}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(ROOTS), required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--every", type=int, default=5, help="keep one frame out of N")
    main(ap.parse_args())
