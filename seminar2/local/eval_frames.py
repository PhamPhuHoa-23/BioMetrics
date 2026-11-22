"""Frame-level and video-level AUC of every pilot run, from its saved checkpoint(s).

The engine reports metrics after averaging scores per video folder, which leaves only a few dozen test units per fold
(very coarse). Here each held-out frame is scored directly: z = logit(real) - logit(attack), AUC with real = positive.

  python eval_frames.py --work C:/Users/admin/Downloads/FAS_data
Writes <work>/pilot_frame_auc.json.
"""
import argparse
import json
import os
import sys

import cv2
import lmdb
import numpy as np
import torch

try:
    import torchvision  # noqa: F401
except Exception:
    # torchvision's compiled ops can be blocked by a Windows Application Control policy. FSL inference only needs
    # rgb_to_grayscale (its output does not enter the class score). Everything else that timm/the model import from
    # torchvision (dataset and transform classes, FrozenBatchNorm2d, ...) is replaced by inert placeholders.
    import importlib.abc
    import importlib.machinery
    import types
    for _k in [m for m in sys.modules if m == "torchvision" or m.startswith("torchvision.")]:
        del sys.modules[_k]

    class _Any(type):
        def __getattr__(cls, name):
            return _Any(name, (), {})

    def _placeholder(name):
        return _Any(name, (), {})

    class _StubModule(types.ModuleType):
        __path__ = []

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return _placeholder(name)

    def _gray(img, num_output_channels=1):
        r, g, b = img.unbind(dim=-3)
        return (0.2989 * r + 0.587 * g + 0.114 * b).unsqueeze(-3)

    class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path, target=None):
            if name == "torchvision" or name.startswith("torchvision."):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)

        def create_module(self, spec):
            m = _StubModule(spec.name)
            if spec.name == "torchvision.transforms.functional":
                m.rgb_to_grayscale = _gray
            return m

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _Finder())
    print("torchvision unavailable (blocked); using inert placeholders for inference", flush=True)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo"))
import infer  # noqa: E402
from consensus_eval import auc_real_positive  # noqa: E402


def load_fold(work, fold):
    root = os.path.join(work, f"Siw-MV2_fold_{fold}")
    env = lmdb.open(os.path.join(root, "lmdb", "SiW-test"), readonly=True, lock=False, readahead=False, max_readers=4)
    items = []
    for fn, lab in (("real_5points.pickle", 1), ("fake_5points.pickle", 0)):
        for ln in torch.load(os.path.join(root, "SiW-test", "lists", fn), weights_only=False):
            items.append((ln.split(" ")[0], lab))
    xs, labels, videos = [], [], []
    with env.begin() as txn:
        for path, lab in items:
            buf = txn.get(path.replace(".jpg", "_crop.jpg").encode())
            img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            xs.append(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (256, 256)))  # uint8, normalised per batch
            labels.append(lab)
            videos.append(path.rsplit("/", 1)[0])
    return np.stack(xs), np.array(labels), np.array(videos)


@torch.no_grad()
def scores(model, x, dev):
    out = []
    for i in range(0, len(x), 64):
        b = torch.from_numpy(x[i:i + 64]).float().div(255.0).sub(0.5).div(0.5).permute(0, 3, 1, 2)
        lg = model(b.to(dev))["cls_out"].float().cpu()
        out.append(lg[:, 0] - lg[:, 1])
    return torch.cat(out).numpy()


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    results = json.load(open(os.path.join(a.work, "pilot_results.json")))
    cache, out = {}, []
    for r in results:
        fold, v, seed = r["fold"], r["variant"], r["seed"]
        if fold not in cache:
            cache[fold] = load_fold(a.work, fold)
        x, labels, videos = cache[fold]
        code = os.path.join(a.work, f"UD_{v}")
        run_id = f"{v}_{fold}_s{seed}"
        row = {"fold": fold, "variant": v, "seed": seed}
        for tag in ("latest", "best"):
            ckpt = os.path.join(code, "runs", "FSL", run_id, f"{tag}_model.bin")
            if not os.path.exists(ckpt):
                continue
            for k in [m for m in list(sys.modules) if m == "model" or m.startswith("model.")]:
                del sys.modules[k]  # a different code variant lives in each folder
            sys.path = [p for p in sys.path if not p.startswith(os.path.join(a.work, "UD_"))]
            model = infer.load(code, ckpt, dev)
            z = scores(model, x, dev)
            uv = np.unique(videos)
            zv = np.array([z[videos == u].mean() for u in uv])
            lv = np.array([labels[videos == u][0] for u in uv])
            row[tag] = {"frame_auc": auc_real_positive(z, labels), "video_auc": auc_real_positive(zv, lv), "n_frames": int(len(z)), "n_videos": int(len(uv))}
            del model
        out.append(row)
        print(run_id, {k: (round(v_["frame_auc"], 4), round(v_["video_auc"], 4)) for k, v_ in row.items() if isinstance(v_, dict)}, flush=True)
    json.dump(out, open(os.path.join(a.work, "pilot_frame_auc.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    main(ap.parse_args())
