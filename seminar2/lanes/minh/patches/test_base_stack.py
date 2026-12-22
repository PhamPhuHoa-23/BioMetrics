"""E2 base configuration (paper Table 4 'Base'): DFM off and SIM off together on the official FSL, CPU, random weights.

Checks that the two K3 switches stack: train-mode forward runs, never calls mc_mask, the classifier logits get a
gradient, and the eval output equals the SIM-off model (DFM is train-only, so eval is unaffected by it).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
KIET = REPO / "seminar2" / "lanes" / "kiet" / "patches"
sys.path.insert(0, str(KIET))
import ablation_switches  # noqa: E402
import test_ablation_switches as t  # noqa: E402

if not (t.UD / "model" / "fsl.py").exists():
    pytest.skip("docs/UniDefense submodule not checked out", allow_module_level=True)


@pytest.fixture(scope="module")
def base_cls(tmp_path_factory):
    root = tmp_path_factory.mktemp("ud_base")
    for d in t.PKGS:
        shutil.copytree(t.UD / d, root / d)
    ablation_switches.apply(root)
    return t._load_fsl(root)


def test_base_train_step(base_cls, monkeypatch):
    torch.manual_seed(0)
    m = base_cls(**t.KW, disable_dfm=True, disable_sim=True)
    assert m.disable_dfm is True and m.disable_sim is True
    calls = []
    if hasattr(m, "mc_mask"):
        orig = m.mc_mask
        monkeypatch.setattr(m, "mc_mask", lambda *a, **k: calls.append(1) or orig(*a, **k))
    x = t._x(4)
    out = t._train_forward(m, x, 0.9, monkeypatch)
    logits = out["cls_out"]
    logits.float().sum().backward()
    assert not calls, "DFM masking ran although disable_dfm=True"
    g = [p.grad for n, p in m.named_parameters() if p.grad is not None]
    assert g and all(torch.isfinite(x).all() for x in g)


def test_base_eval_equals_sim_off(base_cls):
    torch.manual_seed(0)
    a = base_cls(**t.KW, disable_dfm=False, disable_sim=True)
    b = base_cls(**t.KW, disable_dfm=True, disable_sim=True)
    b.load_state_dict(a.state_dict())
    a.eval(), b.eval()
    x = t._x(2)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    ya, yb = ya["cls_out"], yb["cls_out"]
    assert torch.allclose(ya, yb, atol=1e-6)
