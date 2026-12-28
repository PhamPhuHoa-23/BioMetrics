"""Shared plumbing for re-running the methods the paper compares against, on the group's data.

What it fixes for every method (so numbers are comparable with FSL):
  * leave-one-dataset-out over {msu, casia, oulu, nuaa}: train on the 3 other sources, never on the target;
  * 15% of the videos of every source (crc32 rule, same as multi_source.is_val) are held out of training;
    they are the validation set used to pick the decision threshold (never the target);
  * the model after the last training step is used (no checkpoint chosen on the target);
  * one score per face of the concatenated faces file(s), higher = live, saved as <METHOD>_<target>_s<seed>.npz (key "score").
Nothing here is specific to one method; each method's run.py only builds its model/loss and calls these helpers.
"""
import argparse, os, sys, time, zlib, json, random
from pathlib import Path
import numpy as np
import torch

TARGETS = ("msu", "casia", "oulu", "nuaa")
VAL_FRAC = 0.15


def is_val(video, frac=VAL_FRAC):
    return zlib.crc32(str(video).encode()) % 1000 < int(frac * 1000)


def load_faces(spec):
    parts = [np.load(f, allow_pickle=True) for f in str(spec).split(",")]
    cat = lambda k: np.concatenate([p[k] for p in parts]) if len(parts) > 1 else parts[0][k]
    return {k: cat(k) for k in ("x", "video", "label", "source")}


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def base_parser(method, steps, batch=10):
    ap = argparse.ArgumentParser(description=f"{method} on the leave-one-dataset-out protocol")
    ap.add_argument("--faces", required=True, help="ext.npz,ext2.npz (comma separated)")
    ap.add_argument("--target", required=True, choices=TARGETS)
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--steps", type=int, default=steps)
    ap.add_argument("--batch", type=int, default=batch, help="images per (source, class) group in a step")
    ap.add_argument("--out-dir", default="scores")
    ap.add_argument("--repo", default="", help="folder of the cloned original repo (default: ../lanes/hoa/baselines or ./baselines)")
    ap.add_argument("--weights", default="", help="ImageNet resnet18 weights (resnet18-5c106cde.pth)")
    ap.add_argument("--depth", default="", help="depth.npz made by make_depth.py (methods that need pseudo-depth)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true", help="a few steps on a few faces, to check the plumbing")
    return ap


def find_repo(name, given=""):
    here = Path(__file__).resolve().parent
    for c in ([Path(given)] if given else []) + [here / "repos" / name, Path.cwd() / "repos" / name, Path.cwd() / "baselines" / name,
                                                 here.parent / "lanes" / "hoa" / "baselines" / name]:
        if c.exists():
            return c
    raise FileNotFoundError(f"{name}: run  bash seminar2/handoff_baselines/clone_baselines.sh seminar2/baselines/repos  first, or pass --repo")


class Split:
    """Train / validation / all-faces views for one target."""

    def __init__(self, faces, target, smoke=False, depth=None):
        d = load_faces(faces)
        self.x, self.video, self.label, self.source = d["x"], d["video"].astype(str), d["label"].astype(np.int64), d["source"].astype(str)
        self.n = len(self.label)
        self.target = target
        self.domains = [s for s in TARGETS if s != target]
        self.isval = np.array([is_val(v) for v in self.video])
        self.depth = None if not depth else np.load(depth)["depth"]
        self.groups = {}   # (domain index, class) -> indices of TRAINING faces; class 1 = live
        for di, s in enumerate(self.domains):
            for c in (0, 1):
                idx = np.where((self.source == s) & ~self.isval & (self.label == c))[0]
                self.groups[di, c] = idx[:8] if smoke else idx
        self.val_idx = np.where(np.isin(self.source, self.domains) & self.isval)[0]
        self.score_idx = np.arange(self.n)
        if smoke:   # plumbing check only: score the held-out source faces, nothing else
            self.val_idx = self.val_idx[:64]; self.score_idx = self.val_idx
        self._rng = np.random.RandomState(0)
        self._pos = {g: 0 for g in self.groups}
        self._perm = {g: self.groups[g].copy() for g in self.groups}

    def draw(self, group, k):
        """k training indices of one (domain, class) group, cycling through a shuffled order."""
        out = []
        while len(out) < k:
            if self._pos[group] == 0:
                self._rng.shuffle(self._perm[group])
            take = self._perm[group][self._pos[group]:self._pos[group] + k - len(out)]
            out += take.tolist()
            self._pos[group] = (self._pos[group] + len(take)) % len(self._perm[group])
        return np.array(out)

    def batch(self, k):
        """k images of every (domain, class): returns indices, domain ids, class labels (balanced, as in the SSDG/MADDG family)."""
        idx, dom, lab = [], [], []
        for (di, c) in sorted(self.groups):
            g = self.draw((di, c), k); idx.append(g); dom += [di] * len(g); lab += [c] * len(g)
        return np.concatenate(idx), np.array(dom), np.array(lab)


IMAGENET = (torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))


def to_tensor(x_uint8, device, normalise="imagenet", flip=False, size=None):
    """uint8 [B,H,W,3] RGB -> float [B,3,H,W]. normalise: 'imagenet', 'half' ([-1,1]) or 'unit' ([0,1])."""
    t = torch.from_numpy(np.ascontiguousarray(x_uint8)).to(device).permute(0, 3, 1, 2).float() / 255.0
    if size and t.shape[-1] != size:
        t = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    if flip:
        m = torch.rand(t.shape[0], device=device) < 0.5
        t = torch.where(m.view(-1, 1, 1, 1), t.flip(-1), t)
    if normalise == "imagenet":
        t = (t - IMAGENET[0].to(device)) / IMAGENET[1].to(device)
    elif normalise == "half":
        t = t * 2 - 1
    return t


@torch.no_grad()
def score_all(predict, split, device, batch=96, idx=None, **kw):
    """predict(float tensor [B,3,H,W]) -> [B] score (higher = live). Scores every face (or idx) in a fixed order."""
    idx = split.score_idx if idx is None else idx
    out = np.zeros(split.n, np.float32)
    for i in range(0, len(idx), batch):
        sel = idx[i:i + batch]
        out[sel] = predict(to_tensor(split.x[sel], device, **kw)).float().cpu().numpy()
    return out


def auc(y, z):
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool); n1 = y.sum(); n0 = len(y) - n1
    return float("nan") if n1 == 0 or n0 == 0 else float((rankdata(z)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def finish(method, args, split, scores, t0, extra=None):
    """Save the score file and print the only sanity numbers a runner may look at: AUC on the held-out SOURCE videos."""
    os.makedirs(args.out_dir, exist_ok=True)
    f = Path(args.out_dir) / f"{method}_{args.target}_s{args.seed}.npz"
    np.savez(f, score=scores.astype(np.float32))
    v = split.val_idx
    print(f"{method} target={args.target} seed={args.seed} steps={args.steps} min={(time.time()-t0)/60:.1f} "
          f"source-val frame AUC={auc(split.label[v], scores[v]):.3f}  -> {f}", flush=True)
    json.dump({"method": method, "target": args.target, "seed": args.seed, "steps": args.steps, "val_frame_auc": auc(split.label[v], scores[v]), **(extra or {})}, open(str(f) + ".json", "w"))
