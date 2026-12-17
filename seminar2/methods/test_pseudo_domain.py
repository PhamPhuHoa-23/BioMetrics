"""Tests for the pseudo-domain asymmetric triplet proposal (seminar2/methods/pseudo_domain.py).

  * domain map, wrapper dataset and batch composition (every batch of 40 holds all 5 pseudo-domains)
  * loss properties: finite, ~0 when well separated, prefers attack media kept APART, whereas the
    released FSL triplet (OriginalTripletLoss, binary labels) prefers them collapsed together
  * default behaviour unchanged: with the flag off, `fsl_official_loss` on a real FSL forward is
    bit-identical (torch.equal) to the inline expression of train_synthaspoof.py before the flag
  * end to end on CPU: `--model fsl_official --pseudo-domain-triplet` trains 2 steps on a fake zip
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
UD = REPO_ROOT / "docs" / "UniDefense"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.methods.pseudo_domain import (  # noqa: E402
    DomainLabeledDataset,
    PseudoDomainTripletLoss,
    build_domain_map,
    domain_counts,
)

SPECIES = ["bonafide", "print", "replay_ipad", "replay_samsung", "replay_webcam"]


def _original_triplet_cls():
    """docs/UniDefense/loss/triplet_loss.py::OriginalTripletLoss, loaded by file path (no package side effects)."""
    p = UD / "loss" / "triplet_loss.py"
    if not p.exists():
        pytest.skip("docs/UniDefense submodule not checked out")
    spec = importlib.util.spec_from_file_location("_ud_triplet_loss", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OriginalTripletLoss


def test_domain_map_is_deterministic():
    m = build_domain_map(reversed(SPECIES * 3))
    assert m == {"bonafide": 0, "print": 1, "replay_ipad": 2, "replay_samsung": 3, "replay_webcam": 4}
    with pytest.raises(ValueError):
        build_domain_map(["bonafide"])
    assert domain_counts(torch.tensor([0, 0, 1, 4]), 5) == [2, 1, 0, 0, 1]


class _FakeRec:
    def __init__(self, species):
        self.species = species
        self.label = 0 if species == "bonafide" else 1


class _FakeBase:
    def __init__(self, recs):
        self.records = recs

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return torch.full((3, 4, 4), float(i)), self.records[i].label


def test_wrapper_and_sampler_give_every_pseudo_domain_in_every_batch():
    pytest.importorskip("albumentations")
    from seminar2.train_synthaspoof import SpeciesBalancedBatchSampler

    # unbalanced pool like SynthASpoof (print is the minority species)
    recs = [_FakeRec(s) for s in ["bonafide"] * 50 + ["replay_webcam"] * 30 + ["replay_samsung"] * 30
            + ["replay_ipad"] * 30 + ["print"] * 6]
    ds = DomainLabeledDataset(_FakeBase(recs))
    for i in (0, 60, len(recs) - 1):
        img, label, dom = ds[i]
        assert label == recs[i].label and dom == ds.domain_map[recs[i].species]
        assert float(img[0, 0, 0]) == float(i)
    sampler = SpeciesBalancedBatchSampler(ds.records, batch_size=40, num_steps=50, seed=2022)
    for idx in sampler:
        counts = domain_counts([ds.domain_ids[i] for i in idx], 5)
        assert counts == [20, 5, 5, 5, 5]
        # bona fide first, as FSL's sum_real / sum_fake split requires
        assert all(ds.domain_ids[i] == 0 for i in idx[:20]) and all(ds.domain_ids[i] > 0 for i in idx[20:])


def _clusters(spread: bool, gap: float = 4.0):
    """20 bona fide at the origin; 4 attack media with 5 samples each, far from bona fide.

    spread=True: each medium has its own centre; spread=False: all attacks share one centre.
    """
    g = torch.Generator().manual_seed(0)
    d = 8
    real = 0.05 * torch.randn(20, d, generator=g)
    fakes, doms = [], []
    for k in range(4):
        c = torch.zeros(d)
        c[0] = gap
        if spread:
            c[1 + k] = gap
        fakes.append(c + 0.05 * torch.randn(5, d, generator=g))
        doms += [k + 1] * 5
    feat = torch.cat([real, *fakes])
    domains = torch.tensor([0] * 20 + doms)
    labels = (domains > 0).long()
    return feat, labels, domains


def test_loss_is_finite_and_small_when_separated():
    loss = PseudoDomainTripletLoss()
    feat, _, domains = _clusters(spread=True, gap=20.0)
    v = loss(feat, domains)
    assert torch.isfinite(v) and 0 <= float(v) < 1e-3
    # collapsed features: every anchor at margin 0 -> log 2
    v0 = loss(torch.zeros(10, 4), torch.tensor([0] * 5 + [1, 1, 2, 2, 3]))
    assert torch.isfinite(v0) and abs(float(v0) - float(torch.log(torch.tensor(2.0)))) < 1e-5


def test_singleton_domain_and_gradients_are_finite():
    loss = PseudoDomainTripletLoss()
    feat = torch.randn(9, 16, requires_grad=True)
    domains = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 3])  # domain 3 has no positive: skipped, no NaN
    v = loss(feat, domains)
    v.backward()
    assert torch.isfinite(v) and torch.isfinite(feat.grad).all() and feat.grad.abs().sum() > 0
    # no valid anchor at all -> exactly 0 with a graph
    z = loss(torch.randn(3, 4, requires_grad=True), torch.tensor([0, 1, 2]))
    assert float(z) == 0.0 and z.requires_grad


def test_asymmetry_versus_released_fsl_triplet():
    """The point of the proposal: FSL's own triplet rewards one attack cluster, the new one rewards spread media."""
    ori = _original_triplet_cls()()
    new = PseudoDomainTripletLoss()
    f_spread, labels, domains = _clusters(spread=True)
    f_coll, labels_c, domains_c = _clusters(spread=False)
    assert float(new(f_spread, domains)) < float(new(f_coll, domains_c))
    assert float(ori(f_spread, labels)) > float(ori(f_coll, labels_c))
    # gradient on attack samples of the collapsed configuration pushes media apart (pairwise distance grows)
    f = f_coll.clone().requires_grad_(True)
    new(f, domains_c).backward()
    with torch.no_grad():
        f2 = f - 0.5 * f.grad
        before = torch.cdist(f_coll[20:25].mean(0, keepdim=True), f_coll[25:30].mean(0, keepdim=True))
        after = torch.cdist(f2[20:25].mean(0, keepdim=True), f2[25:30].mean(0, keepdim=True))
    assert float(after) > float(before)


def _old_inline_fsl_official_loss(out_, batch_labels, half, triplet_fn, ce_loss_fn, lambda_lf, lambda_triplet, device):
    """Verbatim body of the fsl_official branch of `_forward_and_loss` before the flag (commit fa9d6f9)."""
    ld_ = out_.get("loss_dict", {})
    l_ce = ce_loss_fn(out_["cls_out"], batch_labels)
    l_lf = (ld_["freq"][:half].mean() + ld_["freq"][half:].mean()) if ld_.get("freq") is not None else torch.tensor(0.0, device=device)
    l_tri = sum(triplet_fn(f, batch_labels) for f in ld_["triplet"]) if ld_.get("triplet") is not None else torch.tensor(0.0, device=device)
    l_aux = torch.tensor(0.0, device=device)
    return l_ce + lambda_lf * l_lf + lambda_triplet * l_tri, l_ce, l_lf, l_tri, l_aux


@pytest.fixture(scope="module")
def official_fsl():
    pytest.importorskip("albumentations")
    pytest.importorskip("timm")
    if not (UD / "model" / "fsl.py").exists():
        pytest.skip("docs/UniDefense submodule not checked out")
    from seminar2.train_synthaspoof import build_model_and_losses

    torch.manual_seed(0)
    net, meta = build_model_and_losses("fsl_official", unidefense_repo=UD)
    return net, meta


def test_default_flag_off_loss_is_bit_identical(official_fsl):
    import numpy as np

    from seminar2.train_synthaspoof import build_argparser, fsl_official_loss

    net, meta = official_fsl
    assert meta["pseudo_domain_triplet"] is False
    assert type(meta["triplet_fn"]).__name__ == "OriginalTripletLoss" and "fsl_triplet_fn" not in meta
    assert build_argparser().parse_args([]).pseudo_domain_triplet is False

    half = 4
    torch.manual_seed(1)
    np.random.seed(1)
    x = torch.randn(2 * half, 3, 256, 256)
    y = torch.tensor([0] * half + [1] * half)
    net.train()
    out = net(x, sum_real=half, sum_fake=half)
    ce = nn.CrossEntropyLoss()
    ref = _old_inline_fsl_official_loss(out, y, half, meta["triplet_fn"], ce, 1.0, 0.1, y.device)
    new = fsl_official_loss(out, y, half, triplet_fn=meta["triplet_fn"], ce_loss_fn=ce, lambda_lf=1.0, lambda_triplet=0.1)
    for a, b in zip(ref, new):
        assert torch.equal(a, b)
    assert float(ref[3]) > 0  # the triplet term is live on this batch

    # flag on: same CE / LF, only the triplet term differs
    pd = PseudoDomainTripletLoss()
    doms = torch.tensor([0] * half + [1, 2, 3, 4])
    doms[-1] = 1  # medium 1 has two samples -> a valid attack anchor
    on = fsl_official_loss(out, y, half, triplet_fn=pd, ce_loss_fn=ce, lambda_lf=1.0, lambda_triplet=0.1, triplet_targets=doms)
    assert torch.equal(on[1], ref[1]) and torch.equal(on[2], ref[2])
    assert torch.isfinite(on[3]) and float(on[3]) > 0 and not torch.equal(on[3], ref[3])


def test_flag_rejected_for_other_models():
    pytest.importorskip("albumentations")
    from seminar2.train_synthaspoof import build_model_and_losses

    with pytest.raises(ValueError):
        build_model_and_losses("erm", pseudo_domain_triplet=True)


def test_end_to_end_fsl_official_pseudo_domain_cpu(tmp_path: Path):
    pytest.importorskip("albumentations")
    pytest.importorskip("timm")
    if not (UD / "model" / "fsl.py").exists():
        pytest.skip("docs/UniDefense submodule not checked out")
    from seminar2.data.synthaspoof import index_synthaspoof_zip
    from seminar2.data.test_synthaspoof import _make_fake_synthaspoof_zip
    from seminar2.train_synthaspoof import build_argparser, train_and_evaluate

    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=18)
    records, _ = index_synthaspoof_zip(zp)
    boxes_path = tmp_path / "boxes.json.gz"
    with gzip.open(boxes_path, "wt", encoding="utf-8") as fh:
        json.dump({"boxes": {r.member: [6.0, 6.0, 42.0, 56.0] for r in records}}, fh)
    out_dir = tmp_path / "out"
    args = build_argparser().parse_args([
        "--model", "fsl_official", "--pseudo-domain-triplet", "--run-tag", "fsl_official_pdtri",
        "--unidefense-repo", str(UD), "--zip", str(zp), "--boxes", str(boxes_path), "--require-boxes",
        "--out-dir", str(out_dir), "--steps", "2", "--val-every", "2", "--log-every", "1",
        "--batch-size", "16", "--eval-batch-size", "8", "--max-dev-samples", "20", "--max-test-samples", "20",
        "--workers", "0", "--device", "cpu", "--seed", "2022",
    ])
    summary = train_and_evaluate(args)
    assert summary["model"] == "fsl_official_pdtri" and summary["pseudo_domain_triplet"] is True
    pd = summary["pseudo_domain"]
    assert pd["n_domains"] == 5 and pd["steps_with_all_domains"] == 2 and pd["loss_finite_steps"] == 2
    assert pd["first_counts"] == [8, 2, 2, 2, 2]
    saved = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert saved["pseudo_domain"]["domain_map"]["print"] == 1
