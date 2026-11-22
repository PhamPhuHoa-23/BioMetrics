"""Band-consensus scoring for the FSL model (report section 5.2).

For every image it computes, with one trained FSL checkpoint:
  z0   : live score without masking, z = logit(real) - logit(attack)
  z_i  : live score after removing spectral band i (the DFM disc masks, i = 1..8) from the encoder features
  c_i  = z0 - z_i                       contribution of band i
  s    = z0 - max_i c_i = min_i z_i     consensus score (report section 5.2)
and reports the AUC (real = positive) of z0, s, mean_i z_i, and min over the first K masks.

The head is run exactly as FSL.forward does at test time (extractor -> SIM weights from the decoder's first block ->
attention head -> embedding blocks -> bottleneck -> classifier); the decoder's blocks 2 and 3 are skipped because
they do not change the logits.

Data: a folder with live/ and spoof/ sub-folders of images that are already face crops (use --detect to crop
full frames with the detector from infer.py).

  python consensus_eval.py --repo UniDefense --ckpt best_model.bin --data /path/to/data --out result.json
Without --ckpt the weights are random (pipeline check only; AUC is meaningless).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer  # noqa: E402  (load, make_detector, crop)

IMG = (".jpg", ".jpeg", ".png", ".bmp")


def auc_real_positive(score, is_real):
    """Rank AUC with real = positive class; ties get the average rank."""
    score = np.asarray(score, dtype=np.float64)
    pos = np.asarray(is_real, dtype=bool)
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and score[order[j + 1]] == score[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.no_grad()
def band_scores(model, x):
    """Return z of shape (B, 1 + n_masks): column 0 is unmasked, column i is band i removed."""
    _, ext2, ext3 = model.extractor(x)
    dec1 = model.dec_block1(ext3)
    corr = model.attention_corr(ext2.clone().detach(), dec1.clone().detach(), ext3.shape)

    def head(feat):
        att = model.attention_head(corr, feat)
        emb = model.emb_block2(model.emb_block1(att))
        emb = F.adaptive_avg_pool2d(emb, 1).flatten(1)
        logits = model.classifier(model.dropout(model.act(model.bottleneck(emb))))
        return logits[:, 0] - logits[:, 1]  # class 0 = real

    zs = [head(ext3)]
    freq = torch.fft.fftshift(torch.fft.fft2(ext3, norm=model.freq_norm))
    for mask in model.discs:  # (n_masks, H, W), 0 on the band, 1 elsewhere
        masked = torch.fft.ifft2(torch.fft.ifftshift(freq * mask.reshape(1, 1, *mask.shape)), norm=model.freq_norm).real
        zs.append(head(masked))
    return torch.stack(zs, dim=1)


def preprocess(bgr):
    img = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (256, 256)).astype(np.float32) / 255.0
    return torch.from_numpy((img - 0.5) / 0.5).permute(2, 0, 1)


def list_images(root):
    out = []
    for label, sub in ((1, "live"), (0, "spoof")):
        d = os.path.join(root, sub)
        for dp, _, fs in os.walk(d):
            out += [(os.path.join(dp, f), label) for f in sorted(fs) if f.lower().endswith(IMG)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--detect", action="store_true", help="crop faces from full frames first")
    ap.add_argument("--k", type=int, default=3, help="also report the consensus over the first K masks")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = infer.load(a.repo, a.ckpt, dev)
    det = infer.make_detector() if a.detect else None

    items = list_images(a.data)
    xs, labels, skipped = [], [], 0
    for path, lab in items:
        img = cv2.imread(path)
        if img is None:
            skipped += 1
            continue
        if det is not None:
            img, _ = infer.crop(img, det)
            if img is None:
                skipped += 1
                continue
        xs.append(preprocess(img))
        labels.append(lab)
    print(f"{len(xs)} images ({sum(labels)} live, {len(labels) - sum(labels)} spoof), skipped {skipped}")

    zs, t0 = [], time.time()
    for i in range(0, len(xs), a.batch):
        zs.append(band_scores(model, torch.stack(xs[i:i + a.batch]).to(dev)).cpu())
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    z = torch.cat(zs).numpy()  # (N, 1 + n_masks)
    z0, zi = z[:, 0], z[:, 1:]
    s_all = zi.min(1)
    s_k = zi[:, :a.k].min(1)
    s_with0 = np.minimum(z0, s_all)  # variant that also includes the unmasked score in the minimum
    res = {
        "n": len(xs), "n_live": int(sum(labels)), "n_spoof": int(len(labels) - sum(labels)),
        "n_masks": int(zi.shape[1]), "seconds_per_image_all_masks": dt / max(1, len(xs)),
        "auc": {
            "z0": auc_real_positive(z0, labels),
            "s_min_all_masks": auc_real_positive(s_all, labels),
            f"s_min_first_{a.k}_masks": auc_real_positive(s_k, labels),
            "s_min_with_z0_all_masks": auc_real_positive(s_with0, labels),
            "mean_z_all_masks": auc_real_positive(zi.mean(1), labels),
        },
        "mean_max_contribution": {"live": float((z0 - zi.min(1))[np.array(labels) == 1].mean()),
                                  "spoof": float((z0 - zi.min(1))[np.array(labels) == 0].mean())},
    }
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
        np.save(os.path.splitext(a.out)[0] + "_scores.npy", z)


if __name__ == "__main__":
    main()
