"""Tests of the post-hoc study on synthetic data: protocol (no leakage of enrollment items), thresholds, metrics,
fusion statistics taken from the reference set only, AdaBN and feature-hook shapes (torch parts skip without torch).

  python -m pytest seminar2/posthoc/test_posthoc.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import core as C  # noqa: E402
import analyze as A  # noqa: E402
from seminar2.eval.metrics import roc_auc_exact  # noqa: E402


def toy_items():
    """75 bona fide (selfie + video of the same person share a subject) and 62 attacks, as in the real set."""
    items = []
    for i in range(35):
        for kind in ("selfie", "video"):
            items.append({"id": f"proj--subj{i:02d}_{kind}", "source": "unidata_live", "type": "live"})
    for i in range(5):
        items.append({"id": f"{i}.jpg", "source": "axon_replay", "type": "live"})
    for t, n in zip(C.ATTACK_TYPES, (9, 9, 24, 20)):
        for i in range(n):
            items.append({"id": f"proj--subj{i:02d}", "source": "unidata_antispoofing", "type": t})
    for it in items:
        it["subject"] = C.subject_key(it["id"], it["source"])
    return items


def test_subject_key():
    assert C.subject_key("p--abc_selfie", "unidata_live") == C.subject_key("p--abc_video", "unidata_antispoofing")
    assert C.subject_key("1.jpg", "axon_replay") != C.subject_key("1.jpg", "axon_mannequin")


@pytest.mark.parametrize("k", [5, 10])
def test_draws_never_score_enrolled_items(k):
    items = toy_items()
    lab = np.array([0 if it["type"] == "live" else 1 for it in items])
    subj = [it["subject"] for it in items]
    for r in range(10):
        enr, mask = C.draw_enrollment(lab, subj, k, r)
        assert len(enr) == k and (lab[enr] == 0).all()
        assert not mask[enr].any()
        es = {subj[i] for i in enr}
        assert all(subj[i] not in es for i in np.flatnonzero(mask & (lab == 0)))
        assert mask[lab == 1].all()
        enr2, mask2 = C.draw_enrollment(lab, subj, k, r)
        assert (enr == enr2).all() and (mask == mask2).all()
    assert not np.array_equal(C.draw_enrollment(lab, subj, k, 0)[0], C.draw_enrollment(lab, subj, k, 1)[0])


@pytest.mark.parametrize("k", [5, 10, 40, 100])
def test_enrollment_threshold_bpcer(k):
    rng = np.random.default_rng(k)
    s = rng.random(k)
    thr = C.enrollment_threshold(s, 0.05)
    assert np.mean(s >= thr) <= 0.05
    assert np.mean(s >= np.nextafter(thr, -np.inf) - 1e-12) > 0.05 or thr <= s.min()  # lowest such threshold
    if k < 20:
        assert thr > s.max()


def test_auc_matches_metrics_module_and_weights():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 60); y[:2] = [0, 1]
    s = np.round(rng.random(60), 1)  # ties
    assert abs(C.auc_w(y, s) - roc_auc_exact(y, s)) < 1e-12
    w = rng.integers(0, 3, 60).astype(float); w[:2] = 1
    rep = np.repeat(np.arange(60), w.astype(int))
    assert abs(C.auc_w(y, s, w) - roc_auc_exact(y[rep], s[rep])) < 1e-12


def test_op_metrics_hand_example():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    types = np.array(["live"] * 4 + ["print_a4", "print_a4", "mask_3d_mannequin", "mask_3d_mannequin"])
    s = np.array([0.1, 0.2, 0.6, 0.3, 0.9, 0.4, 0.2, 0.1])
    m = C.op_metrics(y, types, s, 0.5)
    assert m["bpcer"] == 0.25 and m["apcer"]["print_a4"] == 0.5 and m["apcer"]["mask_3d_mannequin"] == 1.0
    assert m["worst_apcer"] == 1.0 and m["acer"] == 0.625


def test_fusion_uses_reference_statistics_only():
    rng = np.random.default_rng(2)
    ref_c, ref_u = rng.normal(size=100), rng.normal(2, 3, size=100)
    c1, u1 = rng.normal(size=10), rng.normal(size=10)
    c2, u2 = np.concatenate([c1, rng.normal(50, 1, 30)]), np.concatenate([u1, rng.normal(50, 1, 30)])
    assert np.allclose(C.zfuse(c1, u1, ref_c, ref_u), C.zfuse(c2, u2, ref_c, ref_u)[:10])
    assert np.allclose(C.rank_fuse(c1, u1, ref_c, ref_u), C.rank_fuse(c2, u2, ref_c, ref_u)[:10])
    f = C.zfuse(ref_c, ref_u, ref_c, ref_u)
    assert abs(f.mean()) < 1e-9


def test_gaussian_mahalanobis_shapes():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(3)
    g = C.fit_gaussian(rng.normal(size=(200, 16)))
    d_in, d_out = C.log_maha2(g, rng.normal(size=(7, 16))), C.log_maha2(g, rng.normal(5, 1, size=(7, 16)))
    assert d_in.shape == (7,) and d_out.mean() > d_in.mean()


# ---------------------------------------------------------------- analysis on a synthetic kernel output
def fake_kernel_output(seed_list=(1, 2, 3), leak=False):
    items = toy_items()
    lab = np.array([0 if it["type"] == "live" else 1 for it in items])
    subj = [it["subject"] for it in items]
    draws = {str(k): [] for k in A.KS}
    for k in A.KS:
        for r in range(10):
            e, m = C.draw_enrollment(lab, subj, k, r)
            draws[str(k)].append({"enroll": e.tolist(), "eval_mask": m.tolist()})
    meta = {"items": items, "draws": draws}
    ckpts = {}
    for fam in ("fsl", "erm"):
        for sd in seed_list:
            rng = np.random.default_rng(sd + (0 if fam == "fsl" else 100))
            s = np.clip(0.5 + 0.2 * (lab - 0.5) + rng.normal(0, 0.2, len(lab)), 0.001, 0.999)
            d = {"name": f"{fam}_nuaa_best_s{sd}", "family": fam, "seed": sd,
                 "ref": {"y": [0] * 50 + [1] * 50, "s": rng.random(100).tolist(), "logd2": rng.normal(5, 1, 100).tolist()},
                 "plain": {"s": s.tolist(), "logd2": rng.normal(5, 1, len(lab)).tolist()},
                 "adabn_all": {"s": rng.random(len(lab)).tolist()}}
            for k in A.KS:
                d[f"adabn_k{k}"] = []
                for r, dr in enumerate(draws[str(k)]):
                    full = [float(v) if m else None for v, m in zip(rng.random(len(lab)), dr["eval_mask"])]
                    if leak:
                        full[dr["enroll"][0]] = 0.5
                    d[f"adabn_k{k}"].append({"r": r, "enroll": dr["enroll"], "enroll_s": rng.random(k).tolist(), "s": full})
            ckpts[d["name"]] = d
    return meta, ckpts


def test_analysis_runs_and_rejects_leakage():
    meta, ckpts = fake_kernel_output()
    res = A.analyze(meta, ckpts, n_boot=20)
    for fam in ("fsl", "erm"):
        dl = res["families"][fam]["deltas"]
        assert abs(dl["a1_k5"]["acer"]["est"]) <= 1 and len(dl["fused"]["auc_mannequin"]["per_seed"]) == 3
        assert dl["a2_k5"]["auc"]["verdict"] in ("improvement", "worse", "no detectable difference")
        # a1 changes only the threshold: AUC of a1 equals AUC of plain on the same draws
        ps = res["families"][fam]["per_seed"]
        for n in ps:
            assert abs(ps[n]["a1_k5"]["auc"] - ps[n]["plain_d5"]["auc"]) < 1e-12
    meta, ckpts = fake_kernel_output(leak=True)
    with pytest.raises(ValueError, match="leakage"):
        A.analyze(meta, ckpts, n_boot=0)


# ---------------------------------------------------------------- torch parts
def tiny_net():
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(4)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc1 = nn.Linear(4, 8)
            self.bn1 = nn.BatchNorm1d(8)
            self.drop = nn.Dropout(0.5)
            self.fc = nn.Linear(8, 2)

        def forward(self, x):
            h = self.pool(self.bn2(self.conv(x))).flatten(1)
            return self.fc(self.drop(self.bn1(self.fc1(h))))
    return Net().eval()


def test_adabn_statistics_restore_and_shapes():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = tiny_net()
    x = torch.randn(10, 3, 16, 16) * 3 + 1
    before = net(x).detach()
    w_before = net.bn2.weight.detach().clone()
    state = C.adabn(net, C.chunks_min2(x, 4), lambda m, t: m(t))
    with torch.no_grad():
        conv = net.conv(x)
    # cumulative average over chunks of sizes 4, 4, 2 (no 1-row tail): mean of chunk means
    parts = C.chunks_min2(x, 4)
    assert [p.shape[0] for p in parts] == [4, 4, 2]
    with torch.no_grad():
        exp = torch.stack([net.conv(p).mean([0, 2, 3]) for p in parts]).mean(0)
    assert torch.allclose(net.bn2.running_mean, exp, atol=1e-5)
    assert not torch.allclose(net.bn2.running_mean, torch.zeros(4))
    assert torch.equal(net.bn2.weight, w_before) and not net.training and not net.drop.training
    out1, out2 = net(x), net(x)
    assert out1.shape == (10, 2) and torch.equal(out1, out2)  # deterministic: dropout stays in eval mode
    net.load_state_dict(state)
    assert torch.allclose(net(x), before)
    del conv


def test_chunks_and_hook_shapes():
    torch = pytest.importorskip("torch")
    for n in (2, 3, 64, 65, 129, 638):
        parts = C.chunks_min2(torch.zeros(n, 1), 64)
        assert sum(p.shape[0] for p in parts) == n and min(p.shape[0] for p in parts) >= 2
    with pytest.raises(ValueError):
        C.chunks_min2(torch.zeros(1, 1))
    net = tiny_net()
    h = C.PenultimateHook(net.fc)
    net(torch.randn(5, 3, 16, 16))
    assert h.feat.shape == (5, 8)
    h.remove()
    with pytest.raises(ValueError):
        C.adabn(net, [torch.randn(1, 3, 16, 16)], lambda m, t: m(t))
