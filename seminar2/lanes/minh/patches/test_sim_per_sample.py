"""Checks of the H3 patch (sim_per_sample.py) on a patched copy of docs/UniDefense, random tensors, CPU.

  * default off: patched FSL == unpatched FSL (eval and train forward), alone and stacked on ablation_switches
  * switch on: the eval score of each image is the same alone and in a batch (batch invariance)
  * released code: the same check fails (the batch dependence the patch removes is real)
  * environment fallback and idempotence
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
        cls = importlib.import_module("model.fsl").FSL
    finally:
        sys.path.remove(str(repo))
        for k in [k for k in sys.modules if k.split(".")[0] in PKGS]:
            del sys.modules[k]
        sys.modules.update(saved)
    return cls


@pytest.fixture(scope="module")
def classes(tmp_path_factory):
    root = tmp_path_factory.mktemp("ud")
    out = {}
    for name in ("plain", "h3", "both"):
        for d in PKGS:
            shutil.copytree(UD / d, root / name / d)
    sim_per_sample.apply(root / "h3")
    ablation_switches.apply(root / "both")
    sim_per_sample.apply(root / "both")
    for name in ("plain", "h3", "both"):
        out[name] = _load(root / name)
    out["root"] = root
    return out


def _x(n=6):
    g = torch.Generator().manual_seed(1)
    return torch.rand(n, 3, 256, 256, generator=g) * 2 - 1


def _pair(a_cls, b_cls, kw_b=None):
    torch.manual_seed(0)
    a = a_cls(**KW)
    b = b_cls(**KW, **(kw_b or {}))
    b.load_state_dict(a.state_dict())
    for m in (a, b):  # past the 500-step warm-up, so SIM acts at full strength (alpha = 1) as in a trained model
        m.cur_step.fill_(1000)
    return a.eval(), b.eval()


def _score(m, x):
    with torch.no_grad():
        return torch.softmax(m(x)["cls_out"], dim=-1)[:, 1]


def test_idempotent(classes):
    assert sim_per_sample.apply(classes["root"] / "h3")[0].startswith("already patched")


@pytest.mark.parametrize("name", ["h3", "both"])
def test_default_matches_released(classes, name, monkeypatch):
    a, b = _pair(classes["plain"], classes[name])
    assert b.sim_per_sample is False
    x = _x()
    assert torch.equal(_score(a, x), _score(b, x))
    for coin in (0.25, 0.75):
        outs = []
        for m in (a, b):
            monkeypatch.setattr(np.random, "rand", lambda *_: coin)
            np.random.seed(7); torch.manual_seed(7); m.train()
            outs.append(m(x, sum_real=3, sum_fake=3))
        assert torch.allclose(outs[0]["cls_out"], outs[1]["cls_out"], atol=1e-6)


def _batch_gap(m, x):
    full = _score(m, x)
    alone = torch.cat([_score(m, x[i:i + 1]) for i in range(len(x))])
    return float((full - alone).abs().max())


def test_switch_on_is_batch_invariant(classes):
    _, b = _pair(classes["plain"], classes["h3"], {"sim_per_sample": True})
    assert b.sim_per_sample is True
    assert _batch_gap(b, _x()) < 1e-5


def test_released_code_is_batch_dependent(classes):
    a, _ = _pair(classes["plain"], classes["plain"])
    assert _batch_gap(a, _x()) > 1e-5


def test_env_fallback(classes, monkeypatch):
    monkeypatch.setenv("FSL_SIM_PER_SAMPLE", "1")
    torch.manual_seed(0)
    assert classes["h3"](**KW).sim_per_sample is True
