"""Seminar 2 demo: live/spoof score for one image or a webcam stream.

Uses the official FSL model (patched UniDefense checkout) and a checkpoint
trained by the group (runs/FSL/<id>/best_model.bin). Preprocessing matches the
OCIM test transform: face crop enlarged 1.3x, resize 256, normalise to [-1, 1].

  python infer.py --repo UniDefense --ckpt best_model.bin --image face.jpg
  python infer.py --repo UniDefense --ckpt best_model.bin --webcam 0
Without --ckpt the model has random weights (for a pipeline check only).
"""
import argparse
import sys

import cv2
import numpy as np
import torch

HAAR = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def load(repo, ckpt, device):
    sys.path.insert(0, repo)
    from model.fsl import FSL
    m = FSL(num_classes=2, mid_depth=256, drop_rate=0.5, freq_norm="ortho", patch_size=16, mc_steps=3, pretrained=None)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
        m.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    return m.eval().to(device)


def crop(frame, det, scale=1.3):
    faces = det.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5)
    if len(faces) == 0:
        return None, None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * scale / 2
    H, W = frame.shape[:2]
    a, b, c, d = int(max(0, cx - s)), int(max(0, cy - s)), int(min(W, cx + s)), int(min(H, cy + s))
    return frame[b:d, a:c], (a, b, c, d)


@torch.no_grad()
def spoof_prob(model, face, device):
    img = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), (256, 256)).astype(np.float32) / 255.0
    x = torch.from_numpy((img - 0.5) / 0.5).permute(2, 0, 1)[None].to(device)
    return torch.softmax(model(x)["cls_out"], 1)[0, 1].item()  # class 1 = attack in OCIM lists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--image")
    ap.add_argument("--webcam", type=int)
    ap.add_argument("--no-detect", action="store_true", help="input is already a face crop (e.g. NUAA Detectedface)")
    ap.add_argument("--threshold", type=float, default=0.5, help="use the threshold chosen on the dev set")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, det = load(a.repo, a.ckpt, dev), cv2.CascadeClassifier(HAAR)
    if a.image:
        img = cv2.imread(a.image)
        face = img if a.no_detect else crop(img, det)[0]
        if face is None:
            print("no face found")
            return
        p = spoof_prob(model, face, dev)
        print(f"spoof probability {p:.3f} -> {'SPOOF' if p > a.threshold else 'LIVE'}")
        return
    cap = cv2.VideoCapture(a.webcam)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        face, box = crop(frame, det)
        if face is not None:
            p = spoof_prob(model, face, dev)
            col = (0, 0, 255) if p > a.threshold else (0, 200, 0)
            cv2.rectangle(frame, box[:2], box[2:], col, 2)
            cv2.putText(frame, f"{'SPOOF' if p > a.threshold else 'LIVE'} {p:.2f}", (box[0], box[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        cv2.imshow("FSL anti-spoofing demo", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
