"""H2 (frequency shortcut audit, Algorithm 1 of Cao and Ma, WACV 2025) and Q3 (SIM batch dependence) on Kaggle.

Models: the final checkpoints of E1 seed 2022 (fsl_official and erm, trained on SynthASpoof).
Source domain: 500 SynthASpoof test images (identity-disjoint split, seed 2022). Target domains: NUAA test lists
and Unidata/Axon, scored through the repository's own cross-domain evaluators with the band filter in front of the model.

Frequency bands: the fftshifted 256x256 spectrum is cut into a 16x16 grid of 16x16-bin cells (256 bands, as in
TASKS.md H2). Algorithm 1: S[band] = mean over images of CE(masked input) - CE(clean input). Dominant bands: the
smallest top-k of S for which keeping only those bands gives source AUC >= tau (0.90). R = k / 256. A = target AUC with
only those bands kept. Controls: all bands kept (must equal the plain model), and the same k drawn at random.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from seminar2 import train_synthaspoof as T  # noqa: E402
from seminar2.data.synthaspoof import (  # noqa: E402
    SynthASpoofZipDataset, index_synthaspoof_zip, load_face_boxes, split_train_dev_test_by_identity)

G = 16
CELL = 16


def cell_mask(cells: list[int], device) -> torch.Tensor:
    m = torch.zeros(G * G, device=device)
    m[list(cells)] = 1.0
    m = m.view(G, G).repeat_interleave(CELL, 0).repeat_interleave(CELL, 1)
    return m


def apply_mask(F: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifft2(torch.fft.ifftshift(F * m, dim=(-2, -1))).real


class BandFilter(torch.nn.Module):
    def __init__(self, net, mask=None):
        super().__init__()
        self.net, self.mask = net, mask

    def forward(self, x):
        if self.mask is not None:
            F = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
            x = apply_mask(F, self.mask)
        return self.net(x)


def probs(net, X, kind, bs=100):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            lg = T.forward_logits(net, X[i:i + bs], kind)
            out.append(torch.softmax(lg, 1)[:, 1].float().cpu())
    return torch.cat(out).numpy()


def ce_each(net, X, y, kind, bs=100):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            lg = T.forward_logits(net, X[i:i + bs], kind)
            out.append(Fn.cross_entropy(lg.float(), y[i:i + bs], reduction="none").cpu())
    return torch.cat(out).numpy()


def auc_at(net, F, y_np, y, kind, cells, device):
    m = cell_mask(cells, device)
    Xm = torch.cat([apply_mask(F[i:i + 100], m) for i in range(0, len(F), 100)])
    return float(roc_auc_score(y_np, probs(net, Xm, kind)))


def find_auc(rep):
    for k in ("auc", "AUC", "roc_auc"):
        if k in rep:
            return float(rep[k])
    for v in rep.values():
        if isinstance(v, dict):
            r = find_auc(v)
            if r is not None:
                return r
    return None


def cross(net, kind, thr, device, nuaa_dir, cd_root, eval_tf, mask):
    w = BandFilter(net, mask).to(device).eval()
    out = {}
    if nuaa_dir:
        r = T.evaluate_crossdata_nuaa({"final": (w, thr)}, kind, device, Path(nuaa_dir), eval_tf)
        out["nuaa"] = find_auc(r["reports"]["final"]) if r else None
    r = T.evaluate_crossdata_unidata_axon({"final": (w, thr)}, kind, device, Path(cd_root), eval_tf)
    out["unidata_axon"] = find_auc(r["reports"]["final"]) if r else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unidefense-repo", required=True)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--ckpt-root", default="/kaggle/input")
    ap.add_argument("--crossdata-root", default="/kaggle/input")
    ap.add_argument("--nuaa-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-source", type=int, default=500)
    ap.add_argument("--tau", type=float, default=0.90)
    ap.add_argument("--random-draws", type=int, default=2)
    ap.add_argument("--skip-cross", action="store_true")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    T.seed_everything(2022)

    records, _ = index_synthaspoof_zip(a.zip)
    _tr, _dv, test_all = split_train_dev_test_by_identity(records, train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15, seed=2022)
    recs = T._stratified_subsample(test_all, a.n_source, seed=2023)
    boxes = load_face_boxes(a.boxes)
    _, eval_tf = T.build_transforms(image_size=256)
    ds = SynthASpoofZipDataset(a.zip, recs, image_size=256, transform=eval_tf, return_metadata=True, face_boxes=boxes,
                               crop_scale=1.3, drop_missing_faces=True)
    X, Y = [], []
    for imgs, lab, _sp, _id in DataLoader(ds, batch_size=100, shuffle=False, num_workers=2):
        X.append(imgs)
        Y.append(lab)
    X = torch.cat(X).to(dev)
    y = torch.cat(Y).long().to(dev)
    y_np = y.cpu().numpy()
    print("source", tuple(X.shape), "spoof share", float(y_np.mean()), flush=True)
    F = torch.fft.fftshift(torch.fft.fft2(X), dim=(-2, -1))

    ck = {}
    for p in Path(a.ckpt_root).rglob("*_final_s2022.pt"):
        ck["fsl_official" if "fsl_official" in p.name else "erm"] = p
    print("checkpoints", ck, flush=True)
    result = {"n_source": int(len(X)), "tau": a.tau, "bands": G * G, "models": {}}
    rng = np.random.default_rng(2022)

    for name in ("fsl_official", "erm"):
        net, meta = T.build_model_and_losses(name, pretrained_path=None, unidefense_repo=Path(a.unidefense_repo))
        blob = torch.load(ck[name], map_location="cpu", weights_only=False)
        net.load_state_dict(blob["state_dict"])
        net.to(dev).eval()
        kind, thr = meta["kind"], float(blob["dev_eer_threshold"])
        R = {"checkpoint": ck[name].name, "dev_threshold": thr}

        clean_auc = float(roc_auc_score(y_np, probs(net, X, kind)))
        full_auc = auc_at(net, F, y_np, y, kind, range(G * G), dev)
        R["source_auc_clean"] = clean_auc
        R["source_auc_all_bands_kept"] = full_auc
        R["roundtrip_check"] = {"abs_auc_diff": abs(clean_auc - full_auc),
                                "max_abs_score_diff": float(np.abs(probs(net, X, kind) - probs(BandFilter(net, cell_mask(range(G * G), dev)), X, kind)).max())}

        ce0 = ce_each(net, X, y, kind)
        S = np.zeros(G * G)
        for b in range(G * G):
            m = cell_mask([b], dev)
            Xb = torch.cat([apply_mask(F[i:i + 100], 1 - m) for i in range(0, len(F), 100)])
            S[b] = float((ce_each(net, Xb, y, kind) - ce0).mean())
        order = np.argsort(-S)
        R["S_grid"] = S.reshape(G, G).tolist()
        R["S_top5"] = [{"band": int(b), "row": int(b // G), "col": int(b % G), "S": float(S[b])} for b in order[:5]]

        curve, k_star = [], None
        for k in range(1, G * G + 1):
            au = auc_at(net, F, y_np, y, kind, order[:k].tolist(), dev)
            curve.append(au)
            if k_star is None and au >= a.tau:
                k_star = k
        R["source_auc_vs_k"] = curve
        R["k_star"] = k_star
        R["R_ratio"] = None if k_star is None else k_star / (G * G)
        print(name, "clean", clean_auc, "k*", k_star, flush=True)

        if not a.skip_cross and k_star is not None:
            dom = cell_mask(order[:k_star].tolist(), dev)
            R["cross_clean"] = cross(net, kind, thr, dev, a.nuaa_dir, a.crossdata_root, eval_tf, None)
            R["cross_dominant_only"] = cross(net, kind, thr, dev, a.nuaa_dir, a.crossdata_root, eval_tf, dom)
            R["cross_random_same_k"] = []
            for _ in range(a.random_draws):
                cells = rng.choice(G * G, size=k_star, replace=False).tolist()
                R["cross_random_same_k"].append(cross(net, kind, thr, dev, a.nuaa_dir, a.crossdata_root, eval_tf, cell_mask(cells, dev)))
        result["models"][name] = R
        (out_dir / "h2_q3.json").write_text(json.dumps(result, indent=1))

        # Q3: SIM batch dependence on 96 source images, batch 1 versus batch 96
        sub = X[:96]
        ys = y_np[:96]
        p96 = probs(net, sub, kind, bs=96)
        p1 = probs(net, sub, kind, bs=1)
        from scipy.stats import spearmanr
        R["q3_batch"] = {
            "n": 96,
            "max_abs_diff": float(np.abs(p96 - p1).max()),
            "mean_abs_diff": float(np.abs(p96 - p1).mean()),
            "spearman": float(spearmanr(p96, p1).correlation),
            "auc_bs96": float(roc_auc_score(ys, p96)) if len(set(ys)) > 1 else None,
            "auc_bs1": float(roc_auc_score(ys, p1)) if len(set(ys)) > 1 else None,
            "label_flips_at_dev_threshold": int(((p96 >= thr) != (p1 >= thr)).sum()),
        }
        (out_dir / "h2_q3.json").write_text(json.dumps(result, indent=1))
        del net
        torch.cuda.empty_cache()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
        for i, nm in enumerate(("fsl_official", "erm")):
            S = np.array(result["models"][nm]["S_grid"])
            im = ax[i].imshow(S, cmap="viridis")
            ax[i].set_title(f"{nm}: S per band (fftshift 16x16 grid)", fontsize=8)
            fig.colorbar(im, ax=ax[i], fraction=0.046)
        fig.tight_layout()
        fig.savefig(out_dir / "freq_shortcut_S.png", dpi=150)
    except Exception as e:  # noqa: BLE001
        result["figure_error"] = repr(e)
    result["elapsed_s"] = round(time.time() - t0, 1)
    (out_dir / "h2_q3.json").write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
