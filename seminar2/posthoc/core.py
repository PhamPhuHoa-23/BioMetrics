"""Post-hoc methods on trained anti-spoofing classifiers (no training): enrollment threshold, AdaBN, one-class
Gaussian score and its fusion with the classifier score. Protocol: seminar2/results/posthoc_20261217/PREREG.md.

Convention (as seminar2/eval/metrics.py): label 0 = bona fide, 1 = attack; score higher = more likely attack;
decision `attack if score >= threshold`.
Numpy parts are used by the local analysis; torch / scikit-learn are imported only inside the functions that need
them (the Kaggle kernel).
"""
from __future__ import annotations

import math

import numpy as np

DRAW_BASE = 20261217
ATTACK_TYPES = ("print_a4", "print_cutout", "replay_screen", "mask_3d_mannequin")


# ---------------------------------------------------------------- enrollment protocol (numpy)
def subject_key(item_id: str, source: str) -> str:
    """Unidata ids are '<project>--<subject>[_selfie|_video]'; selfie and video of a person share a subject.
    Other sources (Axon) carry no subject id, so each file is its own subject."""
    if "--" in item_id:
        s = item_id.split("--", 1)[1]
        for suf in ("_selfie", "_video"):
            if s.endswith(suf):
                s = s[: -len(suf)]
        return "unidata:" + s
    return f"{source}:{item_id}"


def draw_enrollment(labels, subjects, k: int, r: int, base: int = DRAW_BASE):
    """Pick k bona fide items (draw r). Returns (enroll_idx, eval_mask).

    eval_mask is True for every attack and for every bona fide item whose subject is not enrolled; enrolled items
    are therefore never in the evaluation set."""
    labels = np.asarray(labels)
    live = np.flatnonzero(labels == 0)
    if k > len(live):
        raise ValueError("k larger than the bona fide pool")
    rng = np.random.default_rng([base, k, r])
    enroll = np.sort(rng.choice(live, size=k, replace=False))
    enrolled_subjects = {subjects[i] for i in enroll}
    eval_mask = np.array([labels[i] == 1 or subjects[i] not in enrolled_subjects for i in range(len(labels))])
    assert not eval_mask[enroll].any()
    return enroll, eval_mask


def enrollment_threshold(enroll_scores, max_bpcer: float = 0.05) -> float:
    """Lowest threshold (decision `>=`) with BPCER <= max_bpcer on the enrollment scores.

    m = floor(max_bpcer * k) enrollment items may be rejected; threshold = just above the (m+1)-th largest score."""
    s = np.sort(np.asarray(enroll_scores, dtype=np.float64))[::-1]
    if len(s) == 0 or not np.all(np.isfinite(s)):
        raise ValueError("enrollment scores must be finite and not empty")
    if not 0.0 <= max_bpcer < 1.0:
        raise ValueError(f"max_bpcer must be in [0, 1), got {max_bpcer}")
    m = int(math.floor(max_bpcer * len(s) + 1e-9))
    return float(np.nextafter(s[m], np.inf))


# ---------------------------------------------------------------- metrics (numpy, optional item weights)
def auc_w(y, s, w=None) -> float:
    """Mann-Whitney AUC (attack = positive), ties count 1/2, with optional item multiplicities w."""
    y = np.asarray(y); s = np.asarray(s, dtype=np.float64)
    w = np.ones(len(s)) if w is None else np.asarray(w, dtype=np.float64)
    pos, neg = y == 1, y == 0
    sp, sn, wp, wn = s[pos], s[neg], w[pos], w[neg]
    den = wp.sum() * wn.sum()
    if den == 0:
        return float("nan")
    gt = (sp[:, None] > sn[None, :]).astype(np.float64) + 0.5 * (sp[:, None] == sn[None, :])
    return float(wp @ gt @ wn / den)


def op_metrics(y, types, s, thr: float, w=None) -> dict:
    """APCER per attack type, worst-case APCER, BPCER, ACER = (worst APCER + BPCER) / 2 at `attack if s >= thr`."""
    y = np.asarray(y); types = np.asarray(types); s = np.asarray(s, dtype=np.float64)
    w = np.ones(len(s)) if w is None else np.asarray(w, dtype=np.float64)
    out = {"apcer": {}}
    for t in ATTACK_TYPES:
        m = (types == t) & (w > 0)
        if m.any():
            out["apcer"][t] = float((w[m] * (s[m] < thr)).sum() / w[m].sum())
    live = (y == 0) & (w > 0)
    if not out["apcer"] or not live.any():
        raise ValueError("op_metrics needs at least one live item and one attack of a known type")
    out["bpcer"] = float((w[live] * (s[live] >= thr)).sum() / w[live].sum())
    out["worst_apcer"] = max(out["apcer"].values())
    out["acer"] = 0.5 * (out["worst_apcer"] + out["bpcer"])
    return out


def auc_by_type(y, types, s, w=None) -> dict:
    y = np.asarray(y); types = np.asarray(types)
    res = {"pooled": auc_w(y, s, w)}
    for t in ATTACK_TYPES:
        m = (y == 0) | (types == t)
        res[t] = auc_w(y[m], np.asarray(s)[m], None if w is None else np.asarray(w)[m])
    return res


# ---------------------------------------------------------------- one-class fusion (numpy)
def logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def zfuse(c, u, ref_c, ref_u):
    """(z(c) + z(u)) / 2 with mean and SD from the reference (NUAA) arrays only."""
    if np.std(ref_c) == 0 or np.std(ref_u) == 0:
        raise ValueError("the reference scores are constant, z-scores are undefined")
    zc = (np.asarray(c) - np.mean(ref_c)) / np.std(ref_c)
    zu = (np.asarray(u) - np.mean(ref_u)) / np.std(ref_u)
    return 0.5 * (zc + zu)


def ecdf(x, ref):
    ref = np.sort(np.asarray(ref, dtype=np.float64))
    return np.searchsorted(ref, np.asarray(x, dtype=np.float64), side="right") / len(ref)


def rank_fuse(c, u, ref_c, ref_u):
    return 0.5 * (ecdf(c, ref_c) + ecdf(u, ref_u))


def fit_gaussian(feats):
    """Mean + Ledoit-Wolf shrinkage covariance on (n, d) features; returns an object with .mahalanobis (squared)."""
    from sklearn.covariance import LedoitWolf
    return LedoitWolf().fit(np.asarray(feats, dtype=np.float64))


def log_maha2(gauss, feats):
    return np.log(np.maximum(gauss.mahalanobis(np.asarray(feats, dtype=np.float64)), 1e-12))


# ---------------------------------------------------------------- torch helpers
def bn_layers(model):
    import torch.nn as nn
    return [m for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]


def adabn(model, batches, forward):
    """Re-estimate BatchNorm running statistics on `batches` (iterable of input tensors), cumulative average.

    The model stays in eval mode except its BN layers; no gradient; affine weights untouched. Returns the original
    state dict so the caller can restore it with model.load_state_dict(state)."""
    import copy
    import torch
    state = copy.deepcopy(model.state_dict())
    bns = bn_layers(model)
    model.eval()
    momenta = [m.momentum for m in bns]
    n = 0
    try:
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        with torch.no_grad():
            for x in batches:
                if x.shape[0] < 2:
                    raise ValueError("AdaBN batch needs at least 2 crops")
                forward(model, x)
                n += x.shape[0]
        if n == 0:
            raise ValueError("no crops for AdaBN")
    except BaseException:
        model.load_state_dict(state)
        raise
    finally:
        for m, momentum in zip(bns, momenta):
            m.eval()
            m.momentum = momentum
    return state


def chunks_min2(x, size: int = 64):
    """Split a tensor into chunks of at most `size` rows, never leaving a 1-row tail (BatchNorm1d needs 2)."""
    n = x.shape[0]
    if n < 2:
        raise ValueError("need at least 2 rows")
    cuts = list(range(0, n, size))
    parts = [x[a:a + size] for a in cuts]
    if parts[-1].shape[0] == 1:
        import torch
        parts = parts[:-2] + [torch.cat([parts[-2], parts[-1]])]
    return parts


class PenultimateHook:
    """Captures the input of a final nn.Linear (the 512-d penultimate feature)."""

    def __init__(self, linear):
        self.feat = None
        self.h = linear.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.feat = inp[0].detach()

    def remove(self):
        self.h.remove()
