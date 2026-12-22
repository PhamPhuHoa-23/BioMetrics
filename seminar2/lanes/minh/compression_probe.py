"""C1: are compression artefacts what SynthASpoof-trained models read as "spoof"? (prereg: C1_PREREG.md)

Takes a stratified subset of the SynthASpoof test split (identity-disjoint split, seed 2022), crops faces with the
registered MTCNN boxes, re-encodes the crop (JPEG at several qualities, H.264 single frame at two CRFs, a 2x
down-up resample as a no-block-artefact control), then scores every condition with the six E1 final checkpoints
(fsl_official and erm, seeds 2022 to 2024) at their stored dev-EER thresholds. CPU is enough.

  python seminar2/lanes/minh/compression_probe.py --unidefense-repo UNI --zip SynthASpoof.zip --boxes boxes.json.gz \
      --ckpt-root /kaggle/input --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from seminar2 import train_synthaspoof as T  # noqa: E402
from seminar2.data.synthaspoof import (  # noqa: E402
    SynthASpoofZipDataset, index_synthaspoof_zip, load_face_boxes, split_train_dev_test_by_identity)

CONDITIONS = ["clean", "jpeg95", "jpeg75", "jpeg50", "jpeg30", "h264_crf23", "h264_crf35", "down2x"]
MODELS = ("erm", "fsl_official")
SEEDS = (2022, 2023, 2024)


def jpeg(rgb, q):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    assert ok
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def h264(rgb, crf):
    h, w = rgb.shape[:2]
    rgb = np.ascontiguousarray(rgb[: h - h % 2, : w - w % 2])
    h, w = rgb.shape[:2]
    with tempfile.TemporaryDirectory() as d:
        mp4 = os.path.join(d, "f.mp4")
        enc = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                              "-i", "-", "-frames:v", "1", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                              "-pix_fmt", "yuv420p", mp4], input=rgb.tobytes(), capture_output=True)
        if enc.returncode != 0:
            raise RuntimeError(enc.stderr.decode()[-300:])
        dec = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", mp4, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt",
                              "rgb24", "-"], capture_output=True)
        out = np.frombuffer(dec.stdout, dtype=np.uint8)
    assert out.size == h * w * 3, (out.size, h, w)
    return out.reshape(h, w, 3)


def down2x(rgb):
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def degrade(rgb, cond):
    if cond == "clean":
        return rgb
    if cond.startswith("jpeg"):
        return jpeg(rgb, int(cond[4:]))
    if cond.startswith("h264_crf"):
        return h264(rgb, int(cond[8:]))
    if cond == "down2x":
        return down2x(rgb)
    raise ValueError(cond)


class Cached(Dataset):
    def __init__(self, crops, labels, cond, eval_tf):
        self.crops, self.labels, self.cond, self.tf = crops, labels, cond, eval_tf

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        return self.tf(degrade(self.crops[i], self.cond)), self.labels[i]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unidefense-repo", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--ckpt-root", default="/kaggle/input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    T.seed_everything(2022)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    records, _ = index_synthaspoof_zip(a.zip)
    _tr, _dv, test_all = split_train_dev_test_by_identity(records, train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15, seed=2022)
    recs = T._stratified_subsample(test_all, a.n, seed=2024)
    boxes = load_face_boxes(a.boxes)
    raw = SynthASpoofZipDataset(a.zip, recs, image_size=256, transform=lambda x: x, return_metadata=True,
                                face_boxes=boxes, crop_scale=1.3, drop_missing_faces=True)
    crops, labels, species = [], [], []
    for i in range(len(raw)):
        img, lab, sp, _id = raw[i]
        crops.append(np.ascontiguousarray(img))
        labels.append(int(lab))
        species.append(sp)
    y = np.array(labels)
    sp = np.array(species)
    print("subset", len(crops), {s: int((sp == s).sum()) for s in sorted(set(species))}, flush=True)
    _, eval_tf = T.build_transforms(image_size=256)
    res = {"n": len(crops), "per_species": {s: int((sp == s).sum()) for s in sorted(set(species))},
           "conditions": CONDITIONS, "runs": {}}

    ck = {p.name: p for p in Path(a.ckpt_root).rglob("*_final_s20*.pt")}
    for m in MODELS:
        for s in SEEDS:
            name = f"{m}_final_s{s}.pt"
            if name not in ck:
                res["runs"][f"{m}_s{s}"] = {"error": "checkpoint missing"}
                continue
            net, meta = T.build_model_and_losses(m, pretrained_path=None, unidefense_repo=Path(a.unidefense_repo))
            blob = torch.load(ck[name], map_location="cpu", weights_only=False)
            net.load_state_dict(blob["state_dict"])
            net.eval()
            thr = float(blob["dev_eer_threshold"])
            R = {"dev_threshold": thr, "conditions": {}}
            for c in CONDITIONS:
                sc = []
                with torch.no_grad():
                    for xb, _ in DataLoader(Cached(crops, labels, c, eval_tf), batch_size=100, shuffle=False, num_workers=0):
                        sc.append(torch.softmax(T.forward_logits(net, xb, meta["kind"]), 1)[:, 1].numpy())
                sc = np.concatenate(sc)
                live = sc[y == 0]
                e = {"auc": float(roc_auc_score(y, sc)), "live_mean_score": float(live.mean()),
                     "live_median_score": float(np.median(live)), "live_flagged": float((live >= thr).mean()),
                     "apcer_per_species": {s_: float((sc[sp == s_] < thr).mean()) for s_ in sorted(set(species)) if s_ != "bonafide"}}
                R["conditions"][c] = e
                print(m, s, c, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k != "apcer_per_species"}), flush=True)
            res["runs"][f"{m}_s{s}"] = R
            (out / "c1_probe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    res["elapsed_s"] = time.time() - t0
    (out / "c1_probe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
