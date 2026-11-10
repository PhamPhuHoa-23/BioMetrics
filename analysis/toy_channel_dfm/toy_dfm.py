"""Synthetic sanity check for the TC5 proposal (channel x band dynamic masking).

Two-channel 32x32 images (ch0 ~ colour, ch1 ~ infrared). Features = log energy in
NB radial FFT bands per channel, grouped as (channel, band). A logistic regression
is trained by SGD on source domains and tested on an unseen target domain.

Cues:
  stable cue  : spoof has extra energy in band S of channel `stable_ch` (all domains)
  shortcut    : spoof has a strong artefact in band B_src of channel `short_ch` in
                source domains; in the target domain the artefact moves to band B_tgt.
Methods:
  erm      : plain training
  dfm_ch0  : DFM restricted to channel 0 (mirrors DFM on colour features only)
  proposed : DFM over (channel, band) pairs of all channels
Mask choice per sample: among K random groups, zero the one with the largest loss.
"""
import json
import sys
import numpy as np

H = W = 32
NB = 8
K = 4


def radial_bands():
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.linspace(0, r.max() + 1e-9, NB + 1)
    return [(r >= edges[i]) & (r < edges[i + 1]) for i in range(NB)]


BANDS = radial_bands()


def band_noise(rng, n, band, amp):
    spec = (rng.standard_normal((n, H, W)) + 1j * rng.standard_normal((n, H, W))) * BANDS[band]
    return amp * np.fft.ifft2(spec).real * np.sqrt(H * W)


def make(rng, n, short_band, cfg):
    y = rng.integers(0, 2, n)
    x = rng.standard_normal((n, 2, H, W))
    s = y == 1
    x[s, cfg['stable_ch']] += band_noise(rng, s.sum(), cfg['stable_band'], cfg['stable_amp'])
    x[s, cfg['short_ch']] += band_noise(rng, s.sum(), short_band, cfg['short_amp'])
    f = np.abs(np.fft.fft2(x)) ** 2
    feats = np.stack([np.log(f[:, c][:, BANDS[b]].mean(1)) for c in range(2) for b in range(NB)], 1)
    return feats, y


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def auc(score, y):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = y == 1
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


def train(X, y, method, rng, epochs=30, lr=0.05, bs=64):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = (X - mu) / sd
    w = np.zeros(X.shape[1])
    b = 0.0
    groups = list(range(2 * NB)) if method == 'proposed' else list(range(NB))
    for _ in range(epochs):
        idx = rng.permutation(len(y))
        for i in range(0, len(y), bs):
            j = idx[i:i + bs]
            xb, yb = Xn[j].copy(), y[j]
            if method != 'erm':
                cand = rng.choice(groups, K, replace=False)
                losses = []
                for g in cand:
                    xm = xb.copy()
                    xm[:, g] = 0.0
                    p = sigmoid(xm @ w + b)
                    losses.append(-(yb * np.log(p + 1e-12) + (1 - yb) * np.log(1 - p + 1e-12)))
                pick = cand[np.argmax(np.stack(losses), 0)]
                xb[np.arange(len(j)), pick] = 0.0
            p = sigmoid(xb @ w + b)
            g_ = p - yb
            w -= lr * (xb.T @ g_ / len(j) + 1e-3 * w)
            b -= lr * g_.mean()
    assert np.all(np.isfinite(w)) and np.isfinite(b), "non-finite weights"
    return lambda Z: np.einsum("ij,j->i", (Z - mu) / sd, w) + b


def run(cfg, seeds):
    out = {m: [] for m in ['erm', 'dfm_ch0', 'proposed']}
    for s in seeds:
        rng = np.random.default_rng(s)
        Xtr, ytr = make(rng, 3000, cfg['b_src'], cfg)
        Xte, yte = make(rng, 2000, cfg['b_tgt'], cfg)
        for m in out:
            f = train(Xtr, ytr, m, np.random.default_rng(s + 100))
            out[m].append(auc(f(Xte), yte))
    return {m: (float(np.mean(v)), float(np.std(v))) for m, v in out.items()}


if __name__ == "__main__":
    np.seterr(all="ignore")  # macOS Accelerate emits spurious matmul FP warnings; weights are asserted finite
    base = dict(stable_band=3, stable_amp=0.35, short_amp=1.2, b_src=6, b_tgt=7)
    seeds = list(range(10))
    res = {
        'shortcut_in_ch0': run(dict(base, stable_ch=1, short_ch=0), seeds),
        'shortcut_in_ch1': run(dict(base, stable_ch=0, short_ch=1), seeds),
    }
    json.dump({'config': base, 'seeds': seeds, 'K': K, 'NB': NB, 'results': res}, sys.stdout, indent=1)
