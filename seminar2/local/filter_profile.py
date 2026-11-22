"""Radial profile of the learned Fourier filter W of the V5 decision block.

W has shape (512 channels, 8, 5, 2) = complex weight per (channel, row freq u, column freq v) of rfft2 on the 8x8 map.
Row index u in 0..7 stands for frequency min(u, 8-u); column v in 0..4. Radius r = min(u, 8-u) + v (l1 ring, 0..8).
For every checkpoint: mean |W| over channels per ring (starting value is 1.0, identity filter).

  python filter_profile.py --work C:/Users/admin/Downloads/FAS_data
"""
import argparse
import glob
import json
import os

import numpy as np
import torch


def ring_profile(filt, boost=None):
    c = torch.view_as_complex(filt.float().contiguous())
    w = (1.0 + boost * c if boost else c).abs().numpy()  # (C, 8, 5)
    u = np.minimum(np.arange(8), 8 - np.arange(8))[:, None]
    r = u + np.arange(5)[None, :]
    return [float(w[:, r == k].mean()) for k in range(9)]


def main(a):
    rows = []
    for ck in sorted(glob.glob(os.path.join(a.work, f"UD_{a.variant}", "runs", "FSL", "*", "latest_model.bin"))):
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd) if isinstance(sd, dict) else sd
        key = [k for k in sd if k.endswith("emb_block2.filt")][0]
        rows.append({"run": os.path.basename(os.path.dirname(ck)), "profile": ring_profile(sd[key], 20.0 if a.variant == "V7" else None)})
    prof = np.array([r["profile"] for r in rows])
    out = {"runs": rows, "mean": prof.mean(0).tolist(), "sd": prof.std(0).tolist()}
    json.dump(out, open(os.path.join(a.work, f"{a.variant.lower()}_filter_profile.json"), "w"), indent=1)
    print("rings 0..8 mean |W|:", np.round(prof.mean(0), 3))
    print("rings 0..8 sd      :", np.round(prof.std(0), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--variant", default="V5", help="V5 stores W directly, V7 stores delta with W = 1 + 20 * delta")
    main(ap.parse_args())
