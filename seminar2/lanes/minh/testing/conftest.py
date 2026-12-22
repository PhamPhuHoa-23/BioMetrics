"""Shared helpers: put the repo on the path and pull single functions out of scripts that run on import."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
S2 = ROOT / "seminar2"
for p in (ROOT, S2 / "posthoc", S2 / "demo", S2 / "demo" / "web", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def pull(rel: str, *names: str, **extra):
    """Execute only the named top-level functions of a script and return them."""
    tree = ast.parse((S2 / rel).read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(body) == len(names), f"{rel}: expected {names}"
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score, roc_curve

    env = {"np": np, "rankdata": rankdata, "roc_auc_score": roc_auc_score, "roc_curve": roc_curve, **extra}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + body, type_ignores=[]), rel, "exec"), env)
    out = [env[n] for n in names]
    return out[0] if len(out) == 1 else out
