"""Synthetic OCIM data in the exact on-disk format read by UniDefense/dataset/ocim.py.

Purpose: smoke-test the full training/evaluation pipeline before the licensed
datasets arrive. It is NOT a substitute for OULU-NPU, CASIA-MFSD, Replay-Attack
or MSU-MFSD, and no number from it is a reproduction result.

Layout written under ROOT (matching config_template/ocim/data_*.yml):
  ROOT/<X_root>/lists/real_5points.pickle   torch.save(list[str])
  ROOT/<X_root>/lists/fake_5points.pickle
  ROOT/lmdb/<X_root>/                       LMDB: key "<X_root>_crop/<video>/<frame>.jpg" -> JPEG bytes
Each list line: "<X_root>/<video>/<frame>.jpg <label> <x> <y> <w> <h>" (bbox unused with crop: nocrop).

Synthetic task: a face-like ellipse; spoofs carry a weak moire pattern plus lower
contrast; 30% of live faces also carry a faint random-frequency texture, so the
task is not perfectly separable. Each domain has its own colour cast, brightness and moire frequency,
so a model that latches onto one domain's moire frequency (a frequency shortcut)
generalises worse to the held-out domain.
"""
import argparse
import os

import cv2
import lmdb
import numpy as np
import torch

DOMAINS = {  # X_root, colour cast (BGR gain), brightness, moire period (px), moire angle (deg)
    "O": ("Oulu_NPU", (1.00, 0.95, 1.05), 0.95, 3.0, 15),
    "C": ("CASIA_database", (1.10, 1.00, 0.90), 0.80, 4.5, 60),
    "I": ("replayattack", (0.90, 1.05, 1.10), 1.10, 6.0, 100),
    "M": ("MSU-MFSD", (1.05, 1.10, 0.95), 0.70, 8.0, 140),
}


def face(rng, size):
    img = np.full((size, size, 3), rng.uniform(40, 120, 3), np.float32)
    c = size // 2 + rng.integers(-12, 13, 2)
    axes = (int(size * rng.uniform(0.26, 0.32)), int(size * rng.uniform(0.34, 0.40)))
    skin = rng.uniform([120, 140, 170], [170, 185, 220])
    cv2.ellipse(img, tuple(int(v) for v in c), axes, 0, 0, 360, skin.tolist(), -1)
    for dx in (-1, 1):
        cv2.circle(img, (int(c[0] + dx * axes[0] * 0.4), int(c[1] - axes[1] * 0.2)), size // 28, (40, 40, 40), -1)
    cv2.ellipse(img, (int(c[0]), int(c[1] + axes[1] * 0.45)), (axes[0] // 3, size // 40), 0, 0, 360, (60, 60, 140), -1)
    img += rng.normal(0, 6, img.shape)
    return cv2.GaussianBlur(img, (5, 5), 1.2)


def moire(size, period, angle, phase):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    t = np.deg2rad(angle)
    return np.sin(2 * np.pi * (x * np.cos(t) + y * np.sin(t)) / period + phase)


def render(rng, dom, spoof, size):
    _, cast, bright, period, angle = DOMAINS[dom]
    img = face(rng, size)
    img += 3.0 * moire(size, rng.uniform(2.5, 9.0), rng.uniform(0, 180), rng.uniform(0, 6.28))[..., None] * (rng.random() < 0.3)
    if spoof:
        img = 0.8 * img + 0.2 * img.mean()
        img += 4.0 * moire(size, period * rng.uniform(0.9, 1.1), angle + rng.uniform(-8, 8), rng.uniform(0, 6.28))[..., None]
    img = img * np.array(cast, np.float32) * bright
    return np.clip(img, 0, 255).astype(np.uint8)


def build(root, videos, frames, size, seed):
    rng = np.random.default_rng(seed)
    for dom, (xroot, *_rest) in DOMAINS.items():
        os.makedirs(os.path.join(root, xroot, "lists"), exist_ok=True)
        os.makedirs(os.path.join(root, "lmdb", xroot), exist_ok=True)
        env = lmdb.open(os.path.join(root, "lmdb", xroot), map_size=2 ** 32)
        with env.begin(write=True) as txn:
            for label, name in ((0, "real"), (1, "fake")):
                lines = []
                for v in range(videos):
                    for f in range(frames):
                        rel = f"{xroot}/{name}_{v:03d}/{f:04d}.jpg"
                        ok, buf = cv2.imencode(".jpg", render(rng, dom, label == 1, size), [cv2.IMWRITE_JPEG_QUALITY, 92])
                        assert ok
                        txn.put(rel.replace(xroot, xroot + "_crop", 1).encode(), buf.tobytes())
                        lines.append(f"{rel} {label} 0 0 {size} {size}")
                torch.save(lines, os.path.join(root, xroot, "lists", f"{name}_5points.pickle"))
        env.close()
        print(f"{dom} {xroot}: {videos} videos x {frames} frames per class")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--videos", type=int, default=20)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    build(a.root, a.videos, a.frames, a.size, a.seed)
