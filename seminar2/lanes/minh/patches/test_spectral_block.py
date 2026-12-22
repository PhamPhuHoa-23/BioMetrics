"""Checks of the E3 patch (spectral_block.py) on a patched copy of docs/UniDefense, random weights, CPU, no data.

  * default off: patched FSL == unpatched FSL (parameters, eval and train forward), alone and stacked on the H3 and K3 patches
  * switch on: GlobalSpectralBlock replaces ResBlock2; parameter counts of the block and of the whole model are printed (run with -s)
  * output shapes unchanged; decoders 2 and 3 are skipped in eval only and the logits do not change
  * stacked with --sim-per-sample (batch invariance holds) and with the K3 ablation patch; one backward step runs
"""
from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
UD = REPO_ROOT / "docs" / "UniDefense"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "seminar2" / "lanes" / "kiet" / "patches"))
import ablation_switches  # noqa: E402
import sim_per_sample  # noqa: E402
import spectral_block  # noqa: E402

if not (UD / "model" / "fsl.py").exists():
    pytest.skip("docs/UniDefense submodule not checked out", allow_module_level=True)

PKGS = ("model", "loss", "utils")
KW = dict(num_classes=2, mid_depth=256, drop_rate=0.5, freq_norm="ortho", patch_size=16, mc_steps=3, pretrained=None)


def _load(repo: Path):
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in PKGS}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(repo))
    try:
        mod = importlib.import_module("model.fsl")
    finally:
        sys.path.remove(str(repo))
        for k in [k for k in sys.modules if k.split(".")[0] in PKGS]:
            del sys.modules[k]
        sys.modules.update(saved)
    return mod.FSL


@pytest.fixture(scope="module")
def classes(tmp_path_factory):
    root = tmp_path_factory.mktemp("ud")
    names = ("plain", "e3", "all")
    for name in names:
        for d in PKGS:
            shutil.copytree(UD / d, root / name / d)
    spectral_block.apply(root / "e3")
    ablation_switches.apply(root / "all")
    sim_per_sample.apply(root / "all")
    spectral_block.apply(root / "all")
    out = {name: _load(root / name) for name in names}
    out["root"] = root
    return out


def _x(n=6):
    g = torch.Generator().manual_seed(1)
    return torch.rand(n, 3, 256, 256, generator=g) * 2 - 1


def _build(cls, **kw):
    torch.manual_seed(0)
    m = cls(**KW, **kw)
    m.cur_step.fill_(1000)
    return m


def _score(m, x):
    with torch.no_grad():
        return torch.softmax(m(x)["cls_out"], dim=-1)[:, 1]


def _n(module):
    return sum(p.numel() for p in module.parameters())


def test_idempotent(classes):
    assert spectral_block.apply(classes["root"] / "e3")[0].startswith("already patched")


def test_default_matches_released(classes, monkeypatch):
    a = _build(classes["plain"])
    for name in ("e3", "all"):
        b = _build(classes[name])
        assert b.spectral_block is False and b.skip_dec_eval is False
        assert type(b.emb_block2).__name__ == "ResBlock2"
        assert list(a.state_dict()) == list(b.state_dict())
        b.load_state_dict(a.state_dict())
        x = _x()
        a.eval(); b.eval()
        assert torch.equal(_score(a, x), _score(b, x))
        for coin in (0.25, 0.75):
            outs = []
            for m in (a, b):
                monkeypatch.setattr(np.random, "rand", lambda *_: coin)
                np.random.seed(7); torch.manual_seed(7); m.train()
                outs.append(m(x, sum_real=3, sum_fake=3))
            assert torch.allclose(outs[0]["cls_out"], outs[1]["cls_out"], atol=1e-6)
            assert torch.allclose(outs[0]["loss_dict"]["freq"], outs[1]["loss_dict"]["freq"], atol=1e-6)


def test_param_counts(classes):
    a = _build(classes["plain"])
    b = _build(classes["e3"], spectral_block=True)
    assert type(b.emb_block2).__name__ == "GlobalSpectralBlock"
    old, new = _n(a.emb_block2), _n(b.emb_block2)
    tot_a, tot_b = _n(a), _n(b)
    print(f"\nPARAMS ResBlock2 {old:,}  GlobalSpectralBlock {new:,}  FSL released {tot_a:,}  FSL spectral {tot_b:,}  "
          f"(eval-pruned decoders 2+3: {_n(b.dec_block2) + _n(b.dec_block3):,} unused at inference)")
    assert 4.6e6 < old < 4.8e6
    assert 0.55e6 < new < 0.59e6
    assert tot_a - tot_b == old - new
    assert 7.8e6 < tot_b < 7.95e6, tot_b


def test_shapes_unchanged(classes):
    a = _build(classes["plain"])
    b = _build(classes["e3"], spectral_block=True)
    x = _x(4)
    feats = {}
    b.emb_block2.register_forward_hook(lambda m, i, o: feats.update(i=i[0].shape, o=o.shape))
    a.eval(); b.eval()
    assert a(x)["cls_out"].shape == b(x)["cls_out"].shape == (4, 2)
    assert feats["i"] == feats["o"] == (4, 512, 8, 8)
    for m in (a, b):
        m.train()
    oa, ob = a(x, sum_real=2, sum_fake=2), b(x, sum_real=2, sum_fake=2)
    assert oa["cls_out"].shape == ob["cls_out"].shape
    assert set(oa["loss_dict"]) == set(ob["loss_dict"])
    for k in oa["loss_dict"]:
        for u, v in zip(oa["loss_dict"][k] if isinstance(oa["loss_dict"][k], list) else [oa["loss_dict"][k]],
                        ob["loss_dict"][k] if isinstance(ob["loss_dict"][k], list) else [ob["loss_dict"][k]]):
            assert u.shape == v.shape


def test_decoder_skip_changes_cost_not_logits(classes):
    b = _build(classes["e3"], spectral_block=True)
    assert b.skip_dec_eval is True
    x = _x()
    b.eval()
    calls = {"d1": 0, "d2": 0, "d3": 0}
    for k, blk in (("d1", b.dec_block1), ("d2", b.dec_block2), ("d3", b.dec_block3)):
        blk.register_forward_hook(lambda m, i, o, k=k: calls.__setitem__(k, calls[k] + 1))
    s_skip = _score(b, x)
    assert calls == {"d1": 1, "d2": 0, "d3": 0}
    b.skip_dec_eval = False
    s_full = _score(b, x)
    assert calls == {"d1": 2, "d2": 1, "d3": 1}
    assert torch.equal(s_skip, s_full)
    b.skip_dec_eval = True
    b.train()
    b(x, sum_real=3, sum_fake=3)
    assert calls["d2"] == 2 and calls["d3"] == 2, "training must still run every decoder"


def test_released_decoder_skip_alone_keeps_logits(classes):
    a = _build(classes["plain"])
    b = _build(classes["e3"], skip_dec_eval=True)
    assert b.spectral_block is False and b.skip_dec_eval is True
    b.load_state_dict(a.state_dict())
    a.eval(); b.eval()
    assert torch.equal(_score(a, _x()), _score(b, _x()))


def test_stacked_with_h3_and_k3(classes, monkeypatch):
    m = _build(classes["all"], spectral_block=True, sim_per_sample=True)
    assert m.spectral_block and m.sim_per_sample and not m.disable_dfm and not m.disable_sim
    m.eval()
    x = _x()
    full = _score(m, x)
    alone = torch.cat([_score(m, x[i:i + 1]) for i in range(len(x))])
    assert float((full - alone).abs().max()) < 1e-5
    for kw in ({"disable_dfm": True}, {"disable_sim": True}):
        mm = _build(classes["all"], spectral_block=True, sim_per_sample=True, **kw)
        monkeypatch.setattr(np.random, "rand", lambda *_: 0.75)
        mm.train()
        out = mm(_x(4), sum_real=2, sum_fake=2)
        assert out["cls_out"].shape == (4, 2)
        assert torch.isfinite(out["cls_out"]).all()


@pytest.mark.parametrize("coin", [0.25, 0.75])
def test_one_backward_step(classes, monkeypatch, coin):
    m = _build(classes["all"], spectral_block=True, sim_per_sample=True)
    monkeypatch.setattr(np.random, "rand", lambda *_: coin)
    np.random.seed(3); torch.manual_seed(3)
    m.train()
    x = _x(4)
    out = m(x, sum_real=2, sum_fake=2)
    y = torch.tensor([0, 0, 1, 1])
    loss = torch.nn.functional.cross_entropy(out["cls_out"], y) + out["loss_dict"]["freq"].mean()
    loss.backward()
    g = m.emb_block2.filt.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0
    assert all(p.grad is not None for p in m.emb_block2.parameters())
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    before = m.emb_block2.filt.detach().clone()
    opt.step()
    assert not torch.equal(before, m.emb_block2.filt)


def test_env_fallback(classes, monkeypatch):
    monkeypatch.setenv("FSL_SPECTRAL_BLOCK", "1")
    m = _build(classes["e3"])
    assert m.spectral_block is True and m.skip_dec_eval is True
    assert type(m.emb_block2).__name__ == "GlobalSpectralBlock"
    monkeypatch.setenv("FSL_SPECTRAL_BLOCK", "0")
    assert _build(classes["e3"]).spectral_block is False
