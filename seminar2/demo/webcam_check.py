"""Score live webcam frames with the trained FSL checkpoint; saves scores only, never images.

  python seminar2/demo/webcam_check.py --repo docs/UniDefense --ckpt <fsl_nuaa_best_s2022.bin> --out <dir>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).parent))
import infer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--frames", type=int, default=30)
ap.add_argument("--label", default="live", help="what is in front of the camera: live, print, screen")
a = ap.parse_args()

torch.set_num_threads(2)
model, det = infer.load(a.repo, a.ckpt, "cpu"), infer.make_detector()
cap = cv2.VideoCapture(a.cam)
if not cap.isOpened():
    sys.exit("camera not available (permission or device)")
for _ in range(15):  # let exposure settle
    cap.read()
rows = []
for i in range(a.frames):
    ok, frame = cap.read()
    if not ok:
        break
    face, _ = infer.crop(frame, det)
    t = time.time()
    p = None if face is None else infer.spoof_prob(model, face, "cpu")
    rows.append({"i": i, "face": face is not None, "p_spoof": p, "ms": round(1000 * (time.time() - t), 1)})
    time.sleep(0.2)
cap.release()
ps = [r["p_spoof"] for r in rows if r["p_spoof"] is not None]
summary = {"label": a.label, "frames": len(rows), "with_face": len(ps), "detector": type(det).__name__,
           "frame_size": [int(frame.shape[1]), int(frame.shape[0])] if rows else None,
           "mean_p_spoof": round(sum(ps) / len(ps), 4) if ps else None,
           "min_p_spoof": round(min(ps), 4) if ps else None, "max_p_spoof": round(max(ps), 4) if ps else None,
           "called_spoof@0.5": sum(p >= 0.5 for p in ps), "called_spoof@0.057": sum(p >= 0.057 for p in ps)}
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / f"webcam_{a.label}.json").write_text(json.dumps({"summary": summary, "frames": rows}, indent=1) + "\n")
print(json.dumps(summary, indent=1))
