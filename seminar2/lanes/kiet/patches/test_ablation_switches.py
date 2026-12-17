"""Checks that the DFM / SIM ablation switches (ablation_switches.py) change exactly what they should.

Runs on a patched copy of docs/UniDefense (commit 6213c4e) in tmp_path, on random tensors, CPU.
  * defaults: patched FSL with both switches off == unpatched FSL (same weights, train and eval mode)
  * DFM off: with the coin forced to "mask", output == full FSL with the coin forced to "no mask",
    and mc_mask is never called; full FSL with the coin on "mask" does call mc_mask and differs
  * SIM off: attention_head is the identity on F'; the eval forward equals the manual pipeline
    without modulation; the frequency reconstruction loss is unchanged; with SIM on it is not identity
  * the environment-variable fallback sets the switch; the patch is idempotent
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
import torch.nn.functional as F  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
UD = REPO_ROOT / "docs" / "UniDefense"
sys.path.insert(0, str(HERE))
import ablation_switches  # noqa: E402

if not (UD / "model" / "fsl.py").exists():
    pytest.skip("docs/UniDefense submodule not checked out", allow_module_level=True)


PKGS = ("model", "loss", "utils")


def _load_fsl(repo: Path):
    """Import FSL from `repo` under a fresh `model` package, then restore sys.modules."""
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in PKGS}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(repo))
    try:
        mod = importlib.import_module("model.fsl")
        cls = mod.FSL
    finally:
        sys.path.remove(str(repo))
        for k in [k for k in sys.modules if k.split(".")[0] in PKGS]:
            del sys.modules[k]
        sys.modules.update(saved)
    return cls


@pytest.fixture(scope="module")
def classes(tmp_path_factory):
    root = tmp_path_factory.mktemp("ud")
    plain, patched = root / "plain", root / "patched"
    for d in PKGS:  # model/__init__ imports unidefense -> utils.operation; loss for the triplet import
        shutil.copytree(UD / d, plain / d)
        shutil.copytree(UD / d, patched / d)
    ablation_switches.apply(patched)
    return _load_fsl(plain), _load_fsl(patched), patched


KW = dict(num_classes=2, mid_depth=256, drop_rate=0.5, freq_norm="ortho", patch_size=16, mc_steps=3, pretrained=None)


def _pair(cls_a, cls_b, kw_a=None, kw_b=None):
    torch.manual_seed(0)
    a = cls_a(**KW, **(kw_a or {}))
    b = cls_b(**KW, **(kw_b or {}))
    b.load_state_dict(a.state_dict())
    return a, b


def _x(n=4):
    g = torch.Generator().manual_seed(1)
    return torch.rand(n, 3, 256, 256, generator=g) * 2 - 1


def _train_forward(model, x, coin, monkeypatch, seed=7):
    monkeypatch.setattr(np.random, "rand", lambda *a: coin)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.train()
    return model(x, sum_real=x.shape[0] // 2, sum_fake=x.shape[0] - x.shape[0] // 2)


def test_patch_idempotent(classes):
    _, _, patched = classes
    assert ablation_switches.apply(patched)[0].startswith("already patched")


def test_defaults_match_unpatched(classes, monkeypatch):
    plain_cls, patched_cls, _ = classes
    a, b = _pair(plain_cls, patched_cls)
    assert b.disable_dfm is False and b.disable_sim is False
    x = _x()
    a.eval(); b.eval()
    with torch.no_grad():
        assert torch.equal(a(x)["cls_out"], b(x)["cls_out"])
    for coin in (0.25, 0.75):  # without and with the DFM branch
        oa = _train_forward(a, x, coin, monkeypatch)
        ob = _train_forward(b, x, coin, monkeypatch)
        assert torch.allclose(oa["cls_out"], ob["cls_out"], atol=1e-6)
        assert torch.allclose(oa["loss_dict"]["freq"], ob["loss_dict"]["freq"], atol=1e-6)


def test_dfm_off_never_masks(classes, monkeypatch):
    _, patched_cls, _ = classes
    full, off = _pair(patched_cls, patched_cls, kw_b={"disable_dfm": True})
    assert off.disable_dfm is True and full.disable_dfm is False
    calls = {"n": 0}
    orig = type(off).mc_mask

    def spy(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(type(off), "mc_mask", spy)
    x = _x()
    o_off = _train_forward(off, x, 0.75, monkeypatch)       # coin says mask, switch says no
    assert calls["n"] == 0
    o_nomask = _train_forward(full, x, 0.25, monkeypatch)   # coin says no mask
    assert calls["n"] == 0
    assert torch.allclose(o_off["cls_out"], o_nomask["cls_out"], atol=1e-6)
    assert torch.allclose(o_off["loss_dict"]["freq"], o_nomask["loss_dict"]["freq"], atol=1e-6)
    full2, _ = _pair(patched_cls, patched_cls)
    o_mask = _train_forward(full2, x, 0.75, monkeypatch)    # full FSL with the mask branch
    assert calls["n"] == 1
    assert not torch.allclose(o_mask["cls_out"], o_nomask["cls_out"], atol=1e-6)


def test_sim_off_is_identity(classes, monkeypatch):
    _, patched_cls, _ = classes
    full, off = _pair(patched_cls, patched_cls, kw_b={"disable_sim": True})
    feat = torch.randn(2, 256, 16, 16)
    corr = torch.rand(2, 512)  # RFFT2 stacks real and imaginary parts: 2 x 256 channels
    assert off.attention_head(corr, feat) is feat
    full.cur_step.fill_(1000)
    assert not torch.allclose(full.attention_head(corr, feat), feat)

    x = _x()
    off.eval()
    with torch.no_grad():
        _, _, ext3 = off.extractor(x)
        e = off.emb_block2(off.emb_block1(ext3))
        e = F.adaptive_avg_pool2d(e, 1).flatten(1)
        manual = off.classifier(off.dropout(off.act(off.bottleneck(e))))
        assert torch.allclose(off(x)["cls_out"], manual, atol=1e-6)
        full.eval()
        assert not torch.allclose(full(x)["cls_out"], manual, atol=1e-4)
    # the decoder and the frequency reconstruction loss are untouched by SIM off
    o_full = _train_forward(full, x, 0.25, monkeypatch)
    o_off = _train_forward(off, x, 0.25, monkeypatch)
    assert torch.allclose(o_full["loss_dict"]["freq"], o_off["loss_dict"]["freq"], atol=1e-6)


def test_env_fallback(classes, monkeypatch):
    _, patched_cls, _ = classes
    monkeypatch.setenv("FSL_DISABLE_SIM", "1")
    monkeypatch.setenv("FSL_DISABLE_DFM", "1")
    m = patched_cls(**KW)
    assert m.disable_sim and m.disable_dfm
    m2 = patched_cls(**KW, disable_sim=False, disable_dfm=False)  # keyword wins over the environment
    assert not m2.disable_sim and not m2.disable_dfm


def test_train_cli_guards(classes, tmp_path):
    """train_synthaspoof: switches only for fsl_official, and refuse an unpatched UniDefense."""
    pytest.importorskip("cv2")
    pytest.importorskip("albumentations")
    sys.path.insert(0, str(REPO_ROOT))
    from seminar2.train_synthaspoof import build_argparser, build_model_and_losses

    a = build_argparser().parse_args(["--model", "fsl_official", "--disable-dfm", "--disable-sim", "--lambda-lf", "0"])
    assert a.disable_dfm and a.disable_sim and a.lambda_lf == 0.0
    with pytest.raises(ValueError):
        build_model_and_losses("fsl_core", disable_dfm=True)
    _, _, patched = classes
    for repo in (UD, patched):  # unpatched submodule must fail loudly; patched copy must build
        saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in PKGS}
        for k in saved:
            del sys.modules[k]
        try:
            if repo == UD:
                with pytest.raises(RuntimeError):
                    build_model_and_losses("fsl_official", unidefense_repo=repo, disable_sim=True)
            else:
                net, meta = build_model_and_losses("fsl_official", unidefense_repo=repo, disable_dfm=True, disable_sim=True)
                assert net.disable_dfm and net.disable_sim and meta["disable_sim"]
        finally:
            while str(repo) in sys.path:
                sys.path.remove(str(repo))
            for k in [k for k in sys.modules if k.split(".")[0] in PKGS]:
                del sys.modules[k]
            sys.modules.update(saved)
