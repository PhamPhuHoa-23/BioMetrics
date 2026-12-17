"""Unit and real-data regression tests for seminar2/eval/metrics.py."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from seminar2.eval.metrics import (
    bpcer_at_apcer,
    evaluate_predictions,
    measure_model_cost,
    paired_bootstrap_ci,
    roc_auc_exact,
    select_dev_threshold,
    summarize_crossdata_json,
    tpr_at_fpr_strict,
)


def test_roc_auc_exact_with_ties_and_polarity():
    y = [0, 0, 1, 1]
    spoof_scores = [0.1, 0.4, 0.4, 0.9]
    # Pairs: (0.4>0.1)=1, (0.4==0.4)=0.5, (0.9>0.1)=1, (0.9>0.4)=1 -> 3.5/4 = 0.875
    assert math.isclose(roc_auc_exact(y, spoof_scores, score_is_spoof=True), 0.875)
    # UniDefense live-score polarity (1 - spoof_score) must match identically
    live_scores = [1.0 - x for x in spoof_scores]
    assert math.isclose(roc_auc_exact(y, live_scores, score_is_spoof=False), 0.875)


def test_dev_threshold_perfect_separation_has_no_nan():
    dev_y = [0, 0, 0, 1, 1, 1]
    dev_s = [0.05, 0.10, 0.20, 0.80, 0.90, 0.95]
    sel = select_dev_threshold(dev_y, dev_s, criterion="eer")
    assert sel["dev_eer"] == 0.0
    assert math.isfinite(sel["threshold"])
    assert 0.20 < sel["threshold"] < 0.80
    rep = evaluate_predictions(dev_y, dev_s, threshold=sel["threshold"], threshold_source="dev_eer")
    assert rep["hter"] == 0.0
    assert rep["table1_parity_optimistic"]["hter_at_test_eer"] == 0.0
    assert math.isfinite(rep["table1_parity_optimistic"]["test_eer_threshold"])


def test_iso_worst_case_apcer_exposes_masked_species():
    # 10 live samples (all < 0.5 => BPCER = 0%),
    # 9 print spoofs (all >= 0.5 => APCER = 0%),
    # 1 mannequin spoof (< 0.5 => APCER = 100%).
    # Pooled APCER is only 10%, but ISO worst-case APCER MUST be 100%.
    y = [0] * 10 + [1] * 9 + [1]
    s = [0.1] * 10 + [0.9] * 9 + [0.02]
    types = ["live"] * 10 + ["print_a4"] * 9 + ["mask_3d_mannequin"]
    rep = evaluate_predictions(y, s, threshold=0.5, attack_types=types)
    iso = rep["iso_30107_3"]
    assert math.isclose(iso["bpcer"], 0.0)
    assert math.isclose(iso["pooled_apcer"], 0.1)
    assert math.isclose(iso["per_attack_apcer"]["print_a4"], 0.0)
    assert math.isclose(iso["per_attack_apcer"]["mask_3d_mannequin"], 1.0)
    assert math.isclose(iso["worst_case_apcer"], 1.0)
    assert iso["worst_attack_type"] == "mask_3d_mannequin"
    assert math.isclose(iso["iso_acer"], 0.5)


def test_tpr_at_fpr_strict_never_exceeds_budget():
    pos = np.array([0.9, 0.8, 0.6, 0.4, 0.2])
    neg = np.array([0.7, 0.5, 0.3, 0.1] + [0.05] * 16)  # 20 negatives => 1 FP = 5%
    res5 = tpr_at_fpr_strict(pos, neg, 0.05)
    assert res5["actual_fpr"] <= 0.05 + 1e-12
    assert math.isclose(res5["tpr"], 0.6)  # 0.9, 0.8, 0.6 >= 0.6 with only 0.7 as FP (1/20 = 5%)
    res1 = tpr_at_fpr_strict(pos, neg, 0.01)
    assert res1["actual_fpr"] <= 0.01 + 1e-12
    assert math.isclose(res1["tpr"], 0.4)  # 0.9, 0.8 >= 0.8 with 0 FPs


def test_dev_threshold_criteria_bpcer_and_apcer():
    y = [0] * 20 + [1] * 20
    s = np.linspace(0.0, 0.6, 20).tolist() + np.linspace(0.4, 1.0, 20).tolist()
    sel_b = select_dev_threshold(y, s, criterion="bpcer", target_rate=0.05)
    assert sel_b["dev_bpcer"] <= 0.05 + 1e-12
    sel_a = select_dev_threshold(y, s, criterion="apcer", target_rate=0.05)
    assert sel_a["dev_apcer"] <= 0.05 + 1e-12


def test_paired_bootstrap_ci_detects_consistent_gain():
    a = [0.92, 0.93, 0.91, 0.94, 0.90, 0.95]
    b = [0.85, 0.86, 0.84, 0.87, 0.83, 0.88]
    res = paired_bootstrap_ci(a, b, n_boot=1000, seed=42, higher_is_better=True)
    assert res["wins_a_over_b"] == 6
    assert math.isclose(res["mean_diff"], 0.07, abs_tol=1e-9)
    assert res["significant_95"] is True
    assert res["ci95"][0] > 0.0


def test_measure_model_cost_runs_on_tiny_cnn():
    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, kernel_size=3, padding=1),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(8, 2),
    )
    cost = measure_model_cost(net, input_shape=(1, 3, 32, 32), warmup=1, runs=3, device="cpu")
    assert cost["params"] > 0
    assert cost["flops"] > 0
    assert cost["median_ms_per_image"] > 0.0


def test_regression_against_real_crossdata_allseeds_json():
    cd_path = REPO_ROOT / "seminar2/results/crossdata_allseeds_20261113/crossdata_results.json"
    ci_path = REPO_ROOT / "seminar2/results/crossdata_allseeds_20261113/bootstrap_ci.json"
    if not cd_path.exists() or not ci_path.exists():
        pytest.skip("Cross-data result JSONs not present")

    ref = json.loads(ci_path.read_text(encoding="utf-8"))
    summary = summarize_crossdata_json(cd_path, threshold=0.5)

    # Exact match against committed bootstrap_ci.json AUC and 0.5-threshold APCER/BPCER
    assert math.isclose(summary["arms"]["fsl_nuaa_best"]["auc_mean"], ref["arms"]["fsl_best"]["all_attacks"]["mean"], abs_tol=0.001)
    assert math.isclose(summary["arms"]["erm_nuaa_best"]["auc_mean"], ref["arms"]["erm_best"]["all_attacks"]["mean"], abs_tol=0.001)
    assert math.isclose(summary["arms"]["fsl_nuaa_best"]["worst_case_apcer_mean"], 1.0, abs_tol=1e-9)
    assert "mask_3d_mannequin" in summary["arms"]["fsl_nuaa_best"]["worst_attack_types"]
    assert all(
        math.isclose(r["iso_30107_3"]["per_attack_apcer"]["mask_3d_mannequin"], 1.0, abs_tol=1e-9)
        for m, r in summary["per_model"].items()
        if m.startswith("fsl_nuaa_best_")
    )

    for name, ref_at in ref["at_0.5"].items():
        got = summary["per_model"][name]["iso_30107_3"]
        assert abs(got["pooled_apcer"] * 100.0 - ref_at["apcer"]) <= 0.11
        assert abs(got["bpcer"] * 100.0 - ref_at["bpcer"]) <= 0.11


def test_roc_and_det_curve_plots_generate_valid_pngs(tmp_path: Path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    from seminar2.eval.plots import (
        compute_roc_det_curves,
        plot_crossdata_curves,
        plot_det_curves,
        plot_roc_curves,
    )

    y = [0] * 15 + [1] * 15
    s_good = np.linspace(0.05, 0.45, 15).tolist() + np.linspace(0.55, 0.95, 15).tolist()
    s_noisy = np.linspace(0.10, 0.70, 15).tolist() + np.linspace(0.35, 0.90, 15).tolist()
    c1 = compute_roc_det_curves(y, s_good, score_is_spoof=True)
    c2 = compute_roc_det_curves(y, s_noisy, score_is_spoof=True)
    assert math.isclose(c1["auc"], 1.0)
    assert math.isclose(c1["eer"], 0.0)
    assert 0.5 < c2["auc"] < 1.0

    roc_png = plot_roc_curves(
        [{"label": "Model A", **c1}, {"label": "Model B", **c2}],
        tmp_path / "roc.png",
    )
    det_png = plot_det_curves(
        [{"label": "Model A", **c1}, {"label": "Model B", **c2}],
        tmp_path / "det.png",
    )
    for p in (roc_png, det_png):
        assert p.exists()
        raw = p.read_bytes()
        assert len(raw) > 5000
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    cd_path = REPO_ROOT / "seminar2/results/crossdata_allseeds_20261113/crossdata_results.json"
    if cd_path.exists():
        outs = plot_crossdata_curves(cd_path, tmp_path / "crossdata_plots")
        assert set(outs.keys()) == {"roc_models", "det_models", "roc_per_attack"}
        for p in outs.values():
            assert p.exists() and p.stat().st_size > 5000


def test_bpcer_at_apcer_hand_computed():
    # 20 spoofs: 1 of them (0.05) sits below every live score, the rest are high.
    spoof = [0.05] + [0.9] * 19
    # 10 live scores 0.1 .. 1.0; BPCER = fraction of live >= threshold.
    live = [round(0.1 * k, 1) for k in range(1, 11)]
    # APCER <= 5% allows 1 accepted spoof (1/20): the largest threshold with
    # P(spoof < t) <= 0.05 is t = 0.9 -> BPCER = P(live >= 0.9) = 2/10.
    r5 = bpcer_at_apcer(live, spoof, 0.05)
    assert math.isclose(r5["actual_apcer"], 0.05)
    assert math.isclose(r5["threshold"], 0.9)
    assert math.isclose(r5["bpcer"], 0.2)
    # APCER <= 1% allows 0 accepted spoofs: t = 0.05 -> every live score >= t -> BPCER = 1.
    r1 = bpcer_at_apcer(live, spoof, 0.01)
    assert r1["actual_apcer"] == 0.0
    assert math.isclose(r1["bpcer"], 1.0)


def test_bpcer_at_apcer_matches_one_minus_tar_at_far_without_ties():
    rng = np.random.default_rng(0)
    live = rng.normal(0.3, 0.15, 400)
    spoof = rng.normal(0.7, 0.15, 300)
    y = [0] * len(live) + [1] * len(spoof)
    s = np.concatenate([live, spoof]).tolist()
    rep = evaluate_predictions(y, s, threshold=0.5)
    for pct in ("5pct", "1pct"):
        assert 0.0 <= rep[f"bpcer_at_apcer_{pct}"] <= 1.0
        assert rep["operating_points"][f"bpcer_at_apcer_{pct}"]["actual_apcer"] <= (0.05 if pct == "5pct" else 0.01) + 1e-12
        # continuous scores => no ties => ISO BPCER@APCER == 1 - TAR@FAR
        assert math.isclose(rep[f"bpcer_at_apcer_{pct}"], 1.0 - rep[f"tpr_at_fpr_{pct}"], abs_tol=1e-12)
    assert rep["iso_30107_3"]["bpcer20"] == rep["bpcer_at_apcer_5pct"]
    assert rep["iso_30107_3"]["bpcer100"] == rep["bpcer_at_apcer_1pct"]
    # a stricter APCER budget can never lower BPCER
    assert rep["bpcer_at_apcer_1pct"] >= rep["bpcer_at_apcer_5pct"]
    # backward-compatible keys are still present
    for key in ("tpr_at_fpr_5pct", "tpr_at_fpr_1pct", "spoof_tpr_at_bpcer_5pct", "spoof_tpr_at_bpcer_1pct"):
        assert key in rep


def test_bpcer_at_apcer_perfect_separation_is_zero():
    r = bpcer_at_apcer([0.1, 0.2, 0.3], [0.7, 0.8, 0.9], 0.0)
    assert r["bpcer"] == 0.0 and r["actual_apcer"] == 0.0
    assert 0.3 < r["threshold"] <= 0.7
