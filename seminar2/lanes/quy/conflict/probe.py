"""Which image frequencies change their meaning between two domains? Rules: PREREG.md. Scoring only.

  python probe.py                      self test on planted cues (CPU, no data)
  python probe.py --unidefense-repo UNI --zip Z --boxes B --ckpt-root DIR --crossdata-root IN --nuaa-dir N --out OUT --match TXT

m(x) is a head's spoof margin. For a head and a domain,
    D(g) = E[m(x) - m(x without g) | spoof] - E[m(x) - m(x without g) | live],
the part of the live/spoof gap that frequency group g supplies: D > 0 g helps to separate, D < 0 g pushes the wrong way.
A critic is a linear head fitted on ONE domain on the frozen features. Group g conflicts when it helps a critic at home and
hurts the same critic in the other domain.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "capture"), str(HERE.parents[3])]
import bands as B  # noqa: E402

BLOCKS = [(a, b) for a in range(1, 16, 2) for b in range(a + 1, 17, 2)]        # contiguous ranges of ring pairs
GROUPS = [(r, r) for r in range(1, 17)] + BLOCKS                               # 52 groups; the DC bin is never touched
MIN_EFFECT = 0.05                                                              # share of the critic's own live/spoof gap at home
HEADS = ("own", "crit_S", "crit_N", "null_S1", "null_S2")
DIRS = {"S_to_N": ("crit_S", "S", "N"), "N_to_S": ("crit_N", "N", "S")}


def without(x, g, idx):
    return B.remove(x, idx, range(g[0], g[1] + 1))


@torch.no_grad()
def feats(f, x, bs=64):
    return torch.cat([f(x[i:i + bs].to(x.device).float()) for i in range(0, len(x), bs)])


def critic(F, y):
    mu, sd = F.mean(0), F.std(0).clamp_min(1e-6)
    c = LogisticRegression(C=0.1, max_iter=5000).fit(((F - mu) / sd).cpu().numpy(), y)
    w = torch.tensor(c.coef_[0], dtype=torch.float32, device=F.device) / sd
    return w, float(c.intercept_[0]) - float((w * mu).sum())


def gap(v, y):
    return v[y == 1].mean(0) - v[y == 0].mean(0)


def boot(v, y, cl, n=1000, seed=0):
    """Bootstrap of gap(v, y): draw whole clusters (people or identities) within each class. v: images x groups."""
    rng = np.random.default_rng(seed)
    side = []
    for c in (0, 1):
        u, inv = np.unique(cl[y == c], return_inverse=True)
        s = np.zeros((len(u), v.shape[1]))
        np.add.at(s, inv, v[y == c])
        side.append((s, np.bincount(inv).astype(float)))
    out = np.empty((n, v.shape[1]))
    for i in range(n):
        m = []
        for s, k in side:
            j = rng.integers(0, len(k), len(k))
            m.append(s[j].sum(0) / k[j].sum())
        out[i] = m[1] - m[0]
    return np.percentile(out, [0.5, 99.5], axis=0)


def conflicts(home, away, g0):
    """home, away: (values, y, cluster). g0: the critic's clean gap at home. True where the pre-registered rule holds."""
    lo_h, _ = boot(*home)
    _, hi_a = boot(*away)
    dh, da = gap(home[0], home[1]), gap(away[0], away[1])
    ok = (lo_h > 0) & (hi_a < 0) & (dh >= MIN_EFFECT * g0) & (da <= -MIN_EFFECT * g0)
    v, y, cl = away                                             # both halves of the away people must agree on the sign
    for part in (0, 1):
        k = np.zeros(len(y), bool)
        for c in (0, 1):
            u = np.unique(cl[y == c])
            k |= (y == c) & np.isin(cl, u[part::2])
        ok &= gap(v[k], y[k]) < 0
    return ok, dh / g0, da / g0


def analyse(f, own, data, fit, idx, items_u=None):
    """f: image -> features; own: (w, b); data/fit: {domain: (x, y, cluster)}; items_u: item index of every U face."""
    S = data["S"]
    ids = np.unique(S[2])
    half = np.isin(S[2], ids[::2])
    FS, FN = feats(f, fit["S"][0]), feats(f, fit["N"][0])
    k = np.arange(len(FS)) % 2 == 0
    heads = {"own": own, "crit_S": critic(FS, fit["S"][1]), "crit_N": critic(FN, fit["N"][1]),
             "null_S1": critic(FS[k], fit["S"][1][k]), "null_S2": critic(FS[~k], fit["S"][1][~k])}
    W, b = torch.stack([heads[h][0] for h in HEADS], 1), torch.tensor([heads[h][1] for h in HEADS], device=own[0].device)
    marg = lambda x: (feats(f, x) @ W + b).cpu().numpy()                       # images x heads
    M0, M = {}, {}
    for d, (x, *_) in data.items():
        M0[d] = marg(x)
        M[d] = np.stack([M0[d] - marg(without(x, g, idx)) for g in GROUPS], 1)      # images x groups x heads: contribution
    lab = {d: (y, c) for d, (_, y, c) in data.items()}
    if items_u is not None:                                                    # one row per video or picture
        pool = lambda v: np.stack([v[items_u == i].mean(0) for i in range(items_u.max() + 1)])
        M0["U"], M["U"] = pool(M0["U"]), pool(M["U"])
        y = np.array([data["U"][1][items_u == i][0] for i in range(items_u.max() + 1)])
        lab["U"] = (y, np.arange(len(y)))
    h = {n: i for i, n in enumerate(HEADS)}
    R = {"auc": {f"{n}@{d}": float(roc_auc_score(lab[d][0], M0[d][:, i])) for n, i in h.items() for d in data}, "groups": GROUPS}
    g0 = {n: float(gap(M0["S" if n != "crit_N" else "N"][:, i], lab["S" if n != "crit_N" else "N"][0])) for n, i in h.items()}
    R["home_gap"] = g0
    pick = lambda d, n, m=None: (M[d][:, :, h[n]] if m is None else M[d][m][:, :, h[n]],
                                 *(v if m is None else v[m] for v in lab[d]))
    score = []
    for name, (c, home, away) in DIRS.items():
        ok, dh, da = conflicts(pick(home, c), pick(away, c), g0[c])
        R[name] = {"conflict": ok.tolist(), "home": dh.tolist(), "away": da.tolist()}
        score.append(np.minimum(dh, -da))
    n1 = conflicts(pick("S", "null_S1", half), pick("S", "null_S1", ~half), g0["null_S1"])
    n2 = conflicts(pick("S", "null_S2", ~half), pick("S", "null_S2", half), g0["null_S2"])
    R["null"] = {"conflicts": int(n1[0].sum() + n2[0].sum()), "away_min": float(min(n1[2].min(), n2[2].min()))}
    c = np.max(score, 0)
    ce = lambda m, y: np.logaddexp(0, np.where(y == 1, -m, m))
    imp = np.concatenate([ce(M0[d][:, None, 0] - M[d][:, :, 0], lab[d][0][:, None]) - ce(M0[d][:, None, 0], lab[d][0][:, None])
                          for d in ("S", "N")]).mean(0)                        # Algorithm 1 of the paper, on the joint sources
    R["own"] = {d: (gap(M[d][:, :, 0], lab[d][0]) / g0["own"]).tolist() for d in data}
    R["conflict_score"], R["importance"] = c.tolist(), imp.tolist()
    if "U" in data:
        harm = -np.array(R["own"]["U"])
        R["rho"] = {"conflict": float(spearmanr(c, harm)[0]), "importance": float(spearmanr(imp, harm)[0])}
        R["u_items"] = {"margin": M0["U"][:, 0].tolist(), "contribution": np.round(M["U"][:, :, 0], 3).tolist()}
    # one backward pass per head instead of 52 forward passes: Re(conj(X) dm/dX), summed per ring; exact for a linear model
    t = {}
    for d, i in (("S", h["crit_N"]), ("N", h["crit_S"])):
        x, y, _ = data[d]
        rows = []
        for j in range(0, len(x), 32):
            z = x[j:j + 32].float().requires_grad_(True)
            gr, = torch.autograd.grad((f(z) @ W[:, i]).sum(), z)
            Z, G = torch.fft.fft2(z.detach()), torch.fft.fft2(gr)
            e = ((Z * G.conj()).real.sum(1) / z.shape[-1] ** 2).flatten(1)
            o = torch.zeros(len(z), B.N_BANDS, device=x.device)
            rows.append(o.index_add_(1, idx.flatten(), e))
        ring = torch.cat(rows).cpu().numpy()
        est = gap(np.stack([ring[:, a:b_ + 1].sum(1) for a, b_ in GROUPS], 1), y)
        true = gap(M[d][:, :, i], y)
        t[d] = {"spearman": float(spearmanr(est, true)[0]), "sign_agree": float((np.sign(est) == np.sign(true)).mean())}
    R["one_backward"] = t
    return R


def load(path, uni):
    from seminar2 import train_synthaspoof as T
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net, meta = T.build_model_and_losses(blob["model_name"], unidefense_repo=Path(uni))
    net.load_state_dict(blob["state_dict"])
    net.to(dev).eval()
    if meta["kind"] == "fsl_official":
        net.sim_per_sample = True                               # same scores as the released code at batch size 1
    fc = net.fc if meta["kind"] == "erm" else net.classifier.fc
    box = {}
    fc.register_forward_pre_hook(lambda m, a: box.__setitem__("f", a[0]))

    def f(x):
        T.forward_logits(net, x, meta["kind"])
        return box["f"]
    w = (fc.weight[1] - fc.weight[0]).detach()
    return net, f, (w, float(fc.bias[1] - fc.bias[0])), meta["kind"], T


class Toy:
    """Features are band rms values, so the right answer is known. Ring 5 is planted: a spoof cue in S, a live cue in N.
    Ring 12 is a spoof cue in both domains."""

    def __init__(self):
        self.idx = B.band_index(256)

    def f(self, x):
        return B.band_energy(torch.fft.fft2(x), self.idx)[:, 0, 1:].add(1e-6).sqrt() / 256

    def make(self, dom, n, seed, conflict=True):
        g = torch.Generator().manual_seed(seed)
        y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)
        lev = 0.05 * (1 + 0.3 * torch.rand((n, 16), generator=g))
        yt = torch.tensor(y)
        five = yt if dom == "S" or not conflict else 1 - yt
        lev[:, 4] += 0.05 * five
        lev[:, 11] += 0.05 * yt
        x = torch.zeros(n, 1, 256, 256)
        for r in range(1, 17):
            x += B.band_noise((n, 1, 256, 256), self.idx, [r], 1.0, g) * lev[:, r - 1, None, None, None]
        return x, y, np.arange(n) % 10 if dom == "N" else np.arange(n)


def selftest():
    t = Toy()
    one = lambda g: GROUPS.index((g, g))
    for conflict in (True, False):
        data = {d: t.make(d, 60, s, conflict) for d, s in (("S", 1), ("N", 2))}
        fit = {d: t.make(d, 60, s, conflict) for d, s in (("S", 3), ("N", 4))}
        fj = torch.cat([t.f(fit["S"][0]), t.f(fit["N"][0])])
        R = analyse(t.f, critic(fj, np.r_[fit["S"][1], fit["N"][1]]), data, fit, t.idx)
        for d in DIRS:
            c = np.array(R[d]["conflict"])
            assert c[one(5)] == conflict, (conflict, d, R[d]["home"][4], R[d]["away"][4])
            assert not c[one(12)] and not c[[one(r) for r in range(1, 17) if r != 5]].any()
        assert R["null"]["conflicts"] == 0, R["null"]
        print("planted conflict" if conflict else "same cue in both", "| ring 5 away", [round(R[d]["away"][4], 2) for d in DIRS],
              "ring 12 away", [round(R[d]["away"][11], 2) for d in DIRS], "| one backward", R["one_backward"], flush=True)
    print("PROBE_SELFTEST_PASS")


def main():
    ap = argparse.ArgumentParser()
    for a in ("--unidefense-repo", "--zip", "--boxes", "--ckpt-root", "--crossdata-root", "--nuaa-dir", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--match", default="", help="only checkpoints whose path contains this")
    ap.add_argument("--n", type=int, default=400, help="pictures per domain and class")
    ap.add_argument("--crossdata-limit", type=int)
    a, _ = ap.parse_known_args()
    from diag import Collector
    from seminar2 import train_synthaspoof as T
    from seminar2.data.synthaspoof import (SynthASpoofZipDataset, index_synthaspoof_zip, load_face_boxes,
                                           split_train_dev_test_by_identity)
    from train_joint import nuaa, rgb
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs, _ = index_synthaspoof_zip(a.zip)
    tr, _, te = split_train_dev_test_by_identity(recs, train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15, seed=2022)
    boxes = load_face_boxes(a.boxes)
    _, eval_tf = T.build_transforms(image_size=256)
    rng = np.random.default_rng(31)

    def synth(rs):
        sp = sorted({r.species for r in rs} - {"bonafide"})
        take = [r for s, n in [("bonafide", a.n)] + [(s, a.n // len(sp)) for s in sp]
                for r in rng.permutation(np.array([r for r in rs if r.species == s], dtype=object))[:n]]
        ds = SynthASpoofZipDataset(a.zip, take, image_size=256, transform=eval_tf, return_metadata=True, face_boxes=boxes,
                                   crop_scale=1.3, drop_missing_faces=True)
        v = [ds[i] for i in range(len(ds))]
        return torch.stack([q[0] for q in v]).to(dev), np.array([q[1] for q in v]), np.array([str(q[3]) for q in v])

    def real(split):
        """a.n pictures per class, spread evenly over the people."""
        rows = []
        for lab in (0, 1):
            by = {}
            for p, y in rng.permutation(np.array(nuaa(a.nuaa_dir, split), dtype=object)):
                if y == lab:
                    by.setdefault(Path(p).parent.name, []).append((p, lab))
            order = [q for k in range(max(map(len, by.values()))) for v in by.values() for q in v[k:k + 1]]
            rows += order[:a.n]
        return (torch.stack([eval_tf(rgb(p)) for p, _ in rows]).to(dev), np.array([y for _, y in rows]),
                np.array([Path(p).parent.name for p, _ in rows]))

    data, fit = {"S": synth(te), "N": real("test")}, {"S": synth(tr), "N": real("train")}
    k = rng.permutation(len(fit["S"][0]))                      # so that the two null critics see every attack type
    fit["S"] = (fit["S"][0][torch.from_numpy(k).to(dev)], fit["S"][1][k], fit["S"][2][k])
    col = Collector()
    cd = T.evaluate_crossdata_unidata_axon({"final": (col, 0.5)}, "erm", dev, Path(a.crossdata_root), eval_tf, limit=a.crossdata_limit)
    owner = np.concatenate([[i] * len(x) for i, x in enumerate(col.x)])
    y_u = np.array([it["type"] != "live" for it in cd["items"]]).astype(int)
    data["U"] = (torch.cat(col.x).to(dev), y_u[owner], owner)
    idx = B.band_index(256, dev)
    R = {"n": {d: [int((v[1] == c).sum()) for c in (0, 1)] for d, v in data.items()}, "u_types": [it["type"] for it in cd["items"]],
         "u_files": [it["file"] for it in cd["items"]], "runs": {}}
    print(R["n"], "people", {d: len(set(v[2])) for d, v in data.items()}, flush=True)
    for ck in sorted(p for p in Path(a.ckpt_root).rglob("*_final_s*.pt") if a.match in str(p)):
        t0 = time.time()
        net, f, own, kind, _ = load(ck, a.unidefense_repo)
        x = data["S"][0][:4].float()                           # the feature head must reproduce the network's own output
        lg = T.forward_logits(net, x, kind)
        assert torch.allclose(f(x) @ own[0] + own[1], lg[:, 1] - lg[:, 0], atol=1e-3)
        name = f"{ck.parent.name}_{ck.stem}".replace("_final", "")     # joint_* or synth_*
        r = R["runs"][name] = analyse(f, own, data, fit, idx, owner)
        json.dump(R, open(out / "probe.json", "w"))
        show = lambda d: [str(tuple(g)) for g, c in zip(GROUPS, r[d]["conflict"]) if c]
        print(name, f"{time.time() - t0:.0f}s", {k: round(v, 3) for k, v in r["auc"].items()}, "null", r["null"], "rho", r["rho"],
              "S_to_N", show("S_to_N"), "N_to_S", show("N_to_S"), "one_backward", r["one_backward"], flush=True)
        del net
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    selftest() if len(sys.argv) == 1 else main()
