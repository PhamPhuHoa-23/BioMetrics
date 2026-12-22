"""Differential test: the Python metrics against the exact Lean model on random cases with many ties."""
from __future__ import annotations

import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from conftest import pull

import core
from seminar2.eval import metrics as M

HERE = Path(__file__).resolve().parent
LEAN = shutil.which("lean") or os.path.expanduser("~/.elan/bin/lean")
N_CASES = int(os.environ.get("LEAN_CASES", "1500"))
FIELDS = ("auc", "apcer", "bpcer", "hter", "eer_hter", "eer_gap", "bpcer5", "bpcer1", "tar5", "tar1", "rec5", "rec1")

pytestmark = pytest.mark.skipif(not Path(LEAN).exists(), reason="Lean 4 is not installed")


def make_cases(n: int):
    rng = np.random.default_rng(20261222)
    cases = []
    for i in range(n):
        nl, ns = (int(v) for v in rng.integers(1, 41, 2))
        kind = i % 5
        if kind == 0:
            live, spoof = rng.integers(0, 6, nl) / 5.0, rng.integers(0, 6, ns) / 5.0
        elif kind == 1:
            live, spoof = np.round(rng.random(nl), 2), np.round(rng.random(ns) ** 0.5, 2)
        elif kind == 2:
            live, spoof = rng.random(nl), rng.random(ns)
        elif kind == 3:
            live, spoof = rng.beta(0.2, 2, nl).astype(np.float32), rng.beta(2, 0.2, ns).astype(np.float32)
        else:
            live, spoof = rng.normal(-3, 5, nl), rng.normal(3, 5, ns)
        thr = float(rng.choice(np.concatenate([live, spoof]))) if i % 2 else 0.5
        cases.append((live.astype(float), spoof.astype(float), thr))
    return cases


def ask_lean(cases):
    lines = []
    for live, spoof, thr in cases:
        fr = [Fraction(float(v)) for v in (thr, *live, *spoof)]
        den = max(f.denominator for f in fr)  # powers of two, so the largest is a common denominator
        z = [str(int(f * den)) for f in fr]
        lines.append(f"{z[0]}|{' '.join(z[1:1 + len(live)])}|{' '.join(z[1 + len(live):])}")
    run = subprocess.run([LEAN, "--run", str(HERE / "lean" / "Oracle.lean")], input="\n".join(lines) + "\n",
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-800:]
    rows = [dict(zip(FIELDS, map(lambda s: Fraction(*map(int, s.split("/"))), r.split()))) for r in run.stdout.splitlines()]
    assert len(rows) == len(cases) and all(len(r) == len(FIELDS) for r in rows)
    return rows


@pytest.fixture(scope="module")
def answers():
    cases = make_cases(N_CASES)
    return list(zip(cases, ask_lean(cases)))


def close(a, b):
    return abs(float(a) - float(b)) < 1e-9


def test_report_matches_exact_model(answers):
    bad = []
    for i, ((live, spoof, thr), want) in enumerate(answers):
        y = np.r_[np.zeros(len(live), int), np.ones(len(spoof), int)]
        r = M.evaluate_predictions(y, np.r_[live, spoof], threshold=thr)
        got = {"auc": r["auc"], "apcer": r["iso_30107_3"]["pooled_apcer"], "bpcer": r["iso_30107_3"]["bpcer"],
               "hter": r["hter"], "eer_hter": r["table1_parity_optimistic"]["hter_at_test_eer"],
               "bpcer5": r["bpcer_at_apcer_5pct"], "bpcer1": r["bpcer_at_apcer_1pct"], "tar5": r["tpr_at_fpr_5pct"],
               "tar1": r["tpr_at_fpr_1pct"], "rec5": r["spoof_tpr_at_bpcer_5pct"], "rec1": r["spoof_tpr_at_bpcer_1pct"]}
        bad += [(i, k, float(want[k]), v) for k, v in got.items() if not close(want[k], v)]
    assert not bad, f"{len(bad)} mismatches in {len(answers)} cases, first: {bad[:5]}"


def test_returned_thresholds_realise_the_reported_rates(answers):
    for (live, spoof, _), want in answers:
        y, s = np.r_[np.zeros(len(live), int), np.ones(len(spoof), int)], np.r_[live, spoof]
        t = M.select_dev_threshold(y, s, criterion="eer")["threshold"]
        assert close(abs(np.mean(spoof < t) - np.mean(live >= t)), want["eer_gap"])
        for q, key in ((0.05, "bpcer5"), (0.01, "bpcer1")):
            r = M.bpcer_at_apcer(live, spoof, q)
            assert np.mean(spoof < r["threshold"]) <= q + 1e-12
            assert close(np.mean(live >= r["threshold"]), want[key])


AUC_COPIES = {
    "eval/metrics.py": lambda y, s: M.roc_auc_exact(y, s),
    "posthoc/core.py": lambda y, s: core.auc_w(y, s),
    "lanes/nguyen/eval_nuaa_and_crossdata.py":
        lambda y, s, f=pull("lanes/nguyen/eval_nuaa_and_crossdata.py", "_roc_auc_rankdata"): f(y, s),
    "lanes/kiet/ablation/null_sim.py": lambda y, s, f=pull("lanes/kiet/ablation/null_sim.py", "auc"): f(y, s),
    "lanes/minh/error_analysis.py": lambda y, s, f=pull("lanes/minh/error_analysis.py", "auc"): f(y, s),
    "demo/consensus_eval.py": lambda y, s, f=pull("demo/consensus_eval.py", "auc_real_positive"): 1 - f(s, y == 0),
    "results/crossdata_allseeds_20261113/bootstrap.py":
        lambda y, s, f=pull("results/crossdata_allseeds_20261113/bootstrap.py", "auc"):
        f(s, np.flatnonzero(y == 1), np.flatnonzero(y == 0)),
    "results/crossdata_v2_20261112/bootstrap.py":
        lambda y, s, f=pull("results/crossdata_v2_20261112/bootstrap.py", "auc"): f(list(s[y == 1]), list(s[y == 0])),
}


@pytest.mark.parametrize("name", AUC_COPIES)
def test_every_auc_copy_matches_exact_model(answers, name):
    for (live, spoof, _), want in answers[:500]:
        y = np.r_[np.zeros(len(live), int), np.ones(len(spoof), int)]
        assert close(AUC_COPIES[name](y, np.r_[live, spoof]), want["auc"])


EER_COPIES = {
    "lanes/minh/target_threshold.py": lambda y, s, f=pull("lanes/minh/target_threshold.py", "eer_threshold"): f(y, s),
    "lanes/quy/sim_batch_dependence.py": lambda y, s: pull("lanes/quy/sim_batch_dependence.py", "eer_threshold", y=y)(s),
    "kaggle/demo_check_main.py":
        lambda y, s, f=pull("kaggle/demo_check_main.py", "eer_thr"): f([(None, a, b) for a, b in zip(y, s)]),
}


QUY = "lanes/quy/sim_batch_dependence.py"  # another member's lane: reported as an issue, not edited here


@pytest.mark.parametrize("name", [pytest.param(n, marks=[pytest.mark.xfail(strict=True)] if n == QUY else []) for n in EER_COPIES])
def test_every_eer_copy_reaches_the_smallest_gap(answers, name):
    bad = []
    for i, ((live, spoof, _), want) in enumerate(answers[:300]):
        y = np.r_[np.zeros(len(live), int), np.ones(len(spoof), int)]
        t = EER_COPIES[name](y, np.r_[live, spoof])
        gap = abs(np.mean(spoof < t) - np.mean(live >= t))
        if not close(gap, want["eer_gap"]):
            bad.append((i, float(want["eer_gap"]), float(gap)))
    assert not bad, f"{len(bad)} of 300 cases miss the best threshold, first (case, best gap, gap): {bad[:4]}"
