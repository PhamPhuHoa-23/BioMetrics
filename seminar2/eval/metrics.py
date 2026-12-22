"""Unified 5-metric evaluation suite for Face Anti-Spoofing (FAS).

Addresses three protocol flaws audited in the original UniDefense evaluator:
  1. Threshold selected on the target test set (threshold='auto' at test EER).
  2. Checkpoint selection on the target test set.
  3. Pooled APCER only, hiding per-species failure (Chapter 20 / ISO/IEC 30107-3).

The 5 unified metrics reported by this module:
  1. AUC (pooled and per attack species).
  2. HTER at a frozen dev-selected threshold (plus optional optimistic test-EER
     HTER strictly labeled for Table 1 parity only).
  3. Operating-point TPR @ FPR = 5% and 1% (strict FPR <= target bound, both
     live-accept TAR@FAR and spoof-recall@BPCER), plus the ISO/IEC 30107-3 wording
     BPCER@APCER = 5% / 1% (BPCER20 / BPCER100; keys `bpcer_at_apcer_5pct`,
     `bpcer_at_apcer_1pct`). The older TAR@FAR keys are kept for backward compatibility.
  4. ISO/IEC 30107-3 per-attack APCER, worst-case APCER (+ worst attack type),
     BPCER, and ISO ACER = (worst_case_apcer + BPCER) / 2.
  5. Model cost: Params (M), GFLOPs, and median CPU/GPU latency (ms/image).

Label and score convention (explicit, default matches LiveCheck and cross-data):
  - y_true: 0 = live (bona fide), 1 = spoof (presentation attack).
  - scores: continuous spoof score (higher => more likely spoof) when
    `score_is_spoof=True`. Set `score_is_spoof=False` for raw UniDefense scores
    where higher => more likely live.
"""
from __future__ import annotations

import argparse
import json
import statistics as stats
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _to_spoof_scores(scores: Sequence[float], score_is_spoof: bool = True) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores contain NaN or Inf")
    return arr if score_is_spoof else (1.0 - arr)


def _to_binary_labels(y_true: Sequence[int]) -> np.ndarray:
    raw = np.asarray(y_true)
    if raw.ndim != 1:
        raise ValueError(f"y_true must be 1-D, got shape {raw.shape}")
    uniq = set(np.unique(raw).tolist())
    if not uniq.issubset({0, 1}):
        raise ValueError(f"y_true must contain only 0 (live) and 1 (spoof), got {sorted(uniq)}")
    return raw.astype(np.int64)


def _check_same_length(y: np.ndarray, s: np.ndarray) -> None:
    if len(y) != len(s):
        raise ValueError(f"Length mismatch: y_true ({len(y)}) != scores ({len(s)})")


def _just_above(v: float) -> float:
    """A finite value strictly above v, also when v is so large that v + 1e-6 == v."""
    return max(v + 1e-6, float(np.nextafter(v, np.inf)))


def roc_auc_exact(y_true: Sequence[int], scores: Sequence[float], *, score_is_spoof: bool = True) -> float:
    """Exact Mann-Whitney U ROC-AUC with 0.5 tie credit (spoof=1 positive class)."""
    y = _to_binary_labels(y_true)
    s = _to_spoof_scores(scores, score_is_spoof=score_is_spoof)
    _check_same_length(y, s)
    spoof = s[y == 1]
    live = s[y == 0]
    if len(spoof) == 0 or len(live) == 0:
        raise ValueError("Both live (0) and spoof (1) samples are required for AUC")
    # O(N log N) rank-based exact Mann-Whitney U (matches O(N^2) pairwise comparison identically)
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    n = len(sorted_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-based average rank for ties
        ranks[i:j] = avg_rank
        i = j
    inv_ranks = np.empty(n, dtype=np.float64)
    inv_ranks[order] = ranks
    n_pos = float(len(spoof))
    n_neg = float(len(live))
    u = float(inv_ranks[y == 1].sum()) - n_pos * (n_pos + 1.0) / 2.0
    return float(u / (n_pos * n_neg))


def _roc_points_for_positive(pos_scores: np.ndarray, neg_scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact (fpr, tpr, thresholds) where score >= threshold predicts positive."""
    all_scores = np.concatenate([pos_scores, neg_scores])
    uniq_desc = np.unique(all_scores)[::-1]
    # Add +inf sentinel (predict nothing positive) and -inf sentinel (predict all positive)
    thresholds = np.concatenate([[np.inf], uniq_desc, [-np.inf]])
    pos_sorted = np.sort(pos_scores)
    neg_sorted = np.sort(neg_scores)
    n_pos = float(len(pos_sorted))
    n_neg = float(len(neg_sorted))
    # Count elements >= t via searchsorted(side='left')
    tp = len(pos_sorted) - np.searchsorted(pos_sorted, thresholds, side="left")
    fp = len(neg_sorted) - np.searchsorted(neg_sorted, thresholds, side="left")
    tpr = tp / n_pos
    fpr = fp / n_neg
    return fpr, tpr, thresholds


def tpr_at_fpr_strict(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    max_fpr: float,
) -> dict[str, float]:
    """Maximum TPR achievable under strict FPR <= max_fpr (never exceeds budget)."""
    if not (0.0 <= max_fpr <= 1.0):
        raise ValueError(f"max_fpr must be in [0, 1], got {max_fpr}")
    fpr, tpr, thresholds = _roc_points_for_positive(pos_scores, neg_scores)
    feasible = np.where(fpr <= max_fpr + 1e-12)[0]
    best_idx = int(feasible[np.argmax(tpr[feasible])])
    thr = float(thresholds[best_idx])
    return {
        "tpr": float(tpr[best_idx]),
        "actual_fpr": float(fpr[best_idx]),
        "threshold": thr if np.isfinite(thr) else _just_above(float(np.max(np.concatenate([pos_scores, neg_scores])))),
    }


def bpcer_at_apcer(
    live_scores: Sequence[float],
    spoof_scores: Sequence[float],
    max_apcer: float,
) -> dict[str, float]:
    """ISO/IEC 30107-3 operating point: lowest BPCER under the constraint APCER <= max_apcer.

    Decision rule (same as the rest of this module): score >= threshold => predicted attack.
      APCER(t) = P(spoof score <  t)   (attack accepted as bona fide)
      BPCER(t) = P(live  score >= t)   (bona fide rejected as attack)
    APCER is non-decreasing and BPCER non-increasing in t, so the optimum is the largest
    threshold that still keeps APCER <= max_apcer. Candidate thresholds are the unique
    scores plus +inf, which covers every distinct (APCER, BPCER) pair exactly.

    BPCER@APCER=5% and 1% are also written BPCER20 and BPCER100 in the PAD literature
    (BPCER at APCER = 1/20 and 1/100). The value equals 1 - TAR@FAR on the same scores
    up to the tie convention at the threshold (TAR@FAR in this module uses score <= t
    for acceptance); with no ties at the chosen threshold they coincide.
    """
    if not (0.0 <= max_apcer <= 1.0):
        raise ValueError(f"max_apcer must be in [0, 1], got {max_apcer}")
    live = np.sort(_to_spoof_scores(live_scores))
    spoof = np.sort(_to_spoof_scores(spoof_scores))
    if len(live) == 0 or len(spoof) == 0:
        raise ValueError("bpcer_at_apcer needs both live and spoof scores")
    cands = np.concatenate([np.unique(np.concatenate([live, spoof])), [np.inf]])
    apcer = np.searchsorted(spoof, cands, side="left") / float(len(spoof))
    bpcer = (len(live) - np.searchsorted(live, cands, side="left")) / float(len(live))
    feasible = np.where(apcer <= max_apcer + 1e-12)[0]
    # largest feasible threshold gives the lowest BPCER (feasible is never empty: the
    # smallest candidate has APCER = 0)
    best = int(feasible[-1])
    thr = float(cands[best])
    return {
        "bpcer": float(bpcer[best]),
        "actual_apcer": float(apcer[best]),
        "threshold": thr if np.isfinite(thr) else _just_above(float(cands[-2])),
    }


def _find_eer_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """Find EER and a finite decision threshold (score >= thr => spoof), safe when EER=0."""
    spoof = s[y == 1]
    live = s[y == 0]
    if len(spoof) == 0 or len(live) == 0:
        raise ValueError("Both live (0) and spoof (1) samples are required for EER")

    # Perfect separation case: avoid NaN threshold (bug in UniDefense statistic.py)
    max_live = float(np.max(live))
    min_spoof = float(np.min(spoof))
    if max_live < min_spoof:
        mid = 0.5 * (max_live + min_spoof)
        # For two neighbouring floats the midpoint rounds to one of them; `score >= thr` needs thr > max_live.
        return 0.0, mid if mid > max_live else min_spoof

    uniq = np.unique(s)
    # Candidate thresholds: midpoints + endpoints so ties are handled cleanly
    if len(uniq) > 1:
        mids = 0.5 * (uniq[:-1] + uniq[1:])
        cands = np.concatenate([[uniq[0] - 1e-6], uniq, mids, [_just_above(float(uniq[-1]))]])
    else:
        cands = np.array([uniq[0] - 1e-6, uniq[0], _just_above(float(uniq[0]))])

    spoof_sorted = np.sort(spoof)
    live_sorted = np.sort(live)
    # Predict spoof when score >= thr -> APCER = P(spoof < thr), BPCER = P(live >= thr)
    # Both rates are kept as integer counts over n_live * n_spoof: float rounding used to break exact ties at random
    n_live, n_spoof = len(live_sorted), len(spoof_sorted)
    apcer = np.searchsorted(spoof_sorted, cands, side="left") * n_live
    bpcer = (n_live - np.searchsorted(live_sorted, cands, side="left")) * n_spoof
    # Minimize |APCER - BPCER|, breaking ties by lowest HTER
    best_idx = int(np.lexsort((apcer + bpcer, np.abs(apcer - bpcer)))[0])
    return float((apcer + bpcer)[best_idx] / (2 * n_live * n_spoof)), float(cands[best_idx])


def select_dev_threshold(
    dev_y_true: Sequence[int],
    dev_scores: Sequence[float],
    *,
    criterion: str = "eer",
    target_rate: float = 0.05,
    score_is_spoof: bool = True,
) -> dict[str, Any]:
    """Select an operating threshold strictly on a held-out dev split.

    Criteria:
      - "eer": threshold minimizing |APCER - BPCER| on dev (safe at EER=0).
      - "bpcer": lowest threshold keeping dev BPCER <= target_rate (maximize spoof catch).
      - "apcer": highest threshold keeping dev APCER <= target_rate (door-lock security).
    """
    y = _to_binary_labels(dev_y_true)
    s = _to_spoof_scores(dev_scores, score_is_spoof=score_is_spoof)
    _check_same_length(y, s)
    spoof = s[y == 1]
    live = s[y == 0]
    if len(spoof) == 0 or len(live) == 0:
        raise ValueError("Dev split must contain both live (0) and spoof (1) samples")

    if criterion == "eer":
        dev_eer, thr = _find_eer_threshold(y, s)
        return {"criterion": "eer", "threshold": float(thr), "dev_eer": float(dev_eer)}
    if criterion == "bpcer":
        # Positive = spoof (higher score); FPR = BPCER (live >= thr)
        res = tpr_at_fpr_strict(spoof, live, target_rate)
        return {
            "criterion": f"bpcer<={target_rate}",
            "threshold": float(res["threshold"]),
            "dev_bpcer": float(res["actual_fpr"]),
            "dev_spoof_tpr": float(res["tpr"]),
        }
    if criterion == "apcer":
        # Same rule as everywhere else (score >= thr => attack), so a score equal to thr counts as an attack
        res = bpcer_at_apcer(live, spoof, target_rate)
        return {
            "criterion": f"apcer<={target_rate}",
            "threshold": float(res["threshold"]),
            "dev_apcer": float(res["actual_apcer"]),
            "dev_live_tpr": float(1.0 - res["bpcer"]),
        }
    raise ValueError(f"Unsupported criterion {criterion!r}; choose 'eer', 'bpcer', or 'apcer'")


def evaluate_predictions(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    threshold: float = 0.5,
    threshold_source: str = "fixed",
    attack_types: Sequence[str] | None = None,
    score_is_spoof: bool = True,
    include_optimistic_test_eer: bool = True,
    cost: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the unified 5-metric FAS report on test predictions.

    Metrics returned:
      1. auc (+ per_attack_auc when attack_types provided)
      2. hter (at frozen `threshold`), plus `table1_parity_optimistic` (test-EER HTER)
      3. tpr_at_fpr_5pct / tpr_at_fpr_1pct (TAR@FAR = live accept rate at spoof accept <= 5%/1%)
         and spoof_tpr_at_bpcer_5pct / 1pct (spoof detection rate at live reject <= 5%/1%)
         and bpcer_at_apcer_5pct / 1pct (ISO/IEC 30107-3 BPCER20 / BPCER100)
      4. iso_30107_3: bpcer, pooled_apcer, per_attack_apcer, worst_case_apcer,
         worst_attack_type, iso_acer
      5. cost (optional dict from `measure_model_cost`)
    """
    y = _to_binary_labels(y_true)
    s = _to_spoof_scores(scores, score_is_spoof=score_is_spoof)
    _check_same_length(y, s)
    if not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold} (NaN would report zero errors)")
    if attack_types is not None and len(attack_types) != len(y):
        raise ValueError(f"Length mismatch: attack_types ({len(attack_types)}) != y_true ({len(y)})")

    spoof_mask = y == 1
    live_mask = y == 0
    spoof_scores = s[spoof_mask]
    live_scores = s[live_mask]
    if len(spoof_scores) == 0 or len(live_scores) == 0:
        raise ValueError("Evaluation requires both live (0) and spoof (1) samples")

    # 1. AUC (pooled + per attack species)
    pooled_auc = roc_auc_exact(y, s, score_is_spoof=True)
    per_attack_auc: dict[str, float] = {}
    per_attack_apcer: dict[str, float] = {}
    per_attack_counts: dict[str, int] = {}

    # 2 & 4. Thresholded errors (score >= threshold => predicted SPOOF)
    bpcer = float(np.mean(live_scores >= threshold))
    pooled_apcer = float(np.mean(spoof_scores < threshold))
    hter = 0.5 * (pooled_apcer + bpcer)

    if attack_types is not None:
        by_type: dict[str, list[int]] = defaultdict(list)
        for idx, (lbl, atype) in enumerate(zip(y.tolist(), attack_types)):
            if lbl == 1:
                by_type[str(atype)].append(idx)
        for atype in sorted(by_type):
            idxs = np.asarray(by_type[atype], dtype=np.int64)
            sub_spoof = s[idxs]
            per_attack_counts[atype] = int(len(idxs))
            per_attack_apcer[atype] = float(np.mean(sub_spoof < threshold))
            sub_y = np.concatenate([np.zeros(len(live_scores), dtype=np.int64), np.ones(len(sub_spoof), dtype=np.int64)])
            sub_s = np.concatenate([live_scores, sub_spoof])
            per_attack_auc[atype] = roc_auc_exact(sub_y, sub_s, score_is_spoof=True)
        worst_apcer = float(max(per_attack_apcer.values()))
        worst_types = sorted(k for k, v in per_attack_apcer.items() if abs(v - worst_apcer) <= 1e-12)
        worst_type = worst_types[0]
    else:
        worst_types = ["pooled"]
        worst_type = "pooled"
        worst_apcer = pooled_apcer

    iso_acer = 0.5 * (worst_apcer + bpcer)

    # 3. Strict operating points at FPR = 5% and 1%
    # (a) Biometric unlock TAR @ FAR (positive = live via -score; FAR = spoof accepted as live)
    tar_far5 = tpr_at_fpr_strict(-live_scores, -spoof_scores, 0.05)
    tar_far1 = tpr_at_fpr_strict(-live_scores, -spoof_scores, 0.01)
    # (b) Spoof detector recall @ BPCER <= 5% and 1% (positive = spoof via +score; FPR = live rejected)
    spoof_bpcer5 = tpr_at_fpr_strict(spoof_scores, live_scores, 0.05)
    spoof_bpcer1 = tpr_at_fpr_strict(spoof_scores, live_scores, 0.01)
    # (c) ISO/IEC 30107-3 wording of (a): BPCER at APCER <= 5% / 1% (a.k.a. BPCER20 / BPCER100)
    bpcer_apcer5 = bpcer_at_apcer(live_scores, spoof_scores, 0.05)
    bpcer_apcer1 = bpcer_at_apcer(live_scores, spoof_scores, 0.01)

    report: dict[str, Any] = {
        "n_total": int(len(y)),
        "n_live": int(len(live_scores)),
        "n_spoof": int(len(spoof_scores)),
        "threshold": float(threshold),
        "threshold_source": threshold_source,
        "auc": pooled_auc,
        "per_attack_auc": per_attack_auc,
        "hter": hter,
        "tpr_at_fpr_5pct": tar_far5["tpr"],
        "tpr_at_fpr_1pct": tar_far1["tpr"],
        "spoof_tpr_at_bpcer_5pct": spoof_bpcer5["tpr"],
        "spoof_tpr_at_bpcer_1pct": spoof_bpcer1["tpr"],
        "bpcer_at_apcer_5pct": bpcer_apcer5["bpcer"],
        "bpcer_at_apcer_1pct": bpcer_apcer1["bpcer"],
        "operating_points": {
            "live_tar_at_far_5pct": tar_far5,
            "live_tar_at_far_1pct": tar_far1,
            "spoof_recall_at_bpcer_5pct": spoof_bpcer5,
            "spoof_recall_at_bpcer_1pct": spoof_bpcer1,
            "bpcer_at_apcer_5pct": bpcer_apcer5,
            "bpcer_at_apcer_1pct": bpcer_apcer1,
        },
        "iso_30107_3": {
            "bpcer": bpcer,
            "pooled_apcer": pooled_apcer,
            "worst_case_apcer": worst_apcer,
            "worst_attack_type": worst_type,
            "worst_attack_types": worst_types,
            "iso_acer": iso_acer,
            "bpcer_at_apcer_5pct": bpcer_apcer5["bpcer"],
            "bpcer_at_apcer_1pct": bpcer_apcer1["bpcer"],
            "bpcer20": bpcer_apcer5["bpcer"],
            "bpcer100": bpcer_apcer1["bpcer"],
            "per_attack_apcer": per_attack_apcer,
            "per_attack_counts": per_attack_counts,
        },
    }

    if include_optimistic_test_eer:
        test_eer, test_thr = _find_eer_threshold(y, s)
        t_bpcer = float(np.mean(live_scores >= test_thr))
        t_apcer = float(np.mean(spoof_scores < test_thr))
        report["table1_parity_optimistic"] = {
            "note": "Threshold chosen on target test set (EER); use ONLY for Table 1 parity, not deployment.",
            "test_eer": test_eer,
            "test_eer_threshold": test_thr,
            "hter_at_test_eer": 0.5 * (t_apcer + t_bpcer),
            "apcer_at_test_eer": t_apcer,
            "bpcer_at_test_eer": t_bpcer,
        }

    if cost is not None:
        report["cost"] = cost

    return report


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for (A - B) across matched seeds or folds."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("values_a and values_b must have the same non-zero length")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("values_a and values_b must be finite")
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    wins = int(np.sum(diffs > 0) if higher_is_better else np.sum(diffs < 0))
    ties = int(np.sum(diffs == 0))
    return {
        "n_pairs": int(len(diffs)),
        "mean_a": float(np.mean(a)),
        "sd_a": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "mean_b": float(np.mean(b)),
        "sd_b": float(np.std(b, ddof=1)) if len(b) > 1 else 0.0,
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci95": [float(lo), float(hi)],
        "wins_a_over_b": wins,
        "ties": ties,
        "higher_is_better": higher_is_better,
        "significant_95": bool((lo > 0.0) or (hi < 0.0)),
    }


def paired_cluster_bootstrap_ci(
    y_true: Sequence[int],
    scores_a_by_seed: Sequence[Sequence[float]],
    scores_b_by_seed: Sequence[Sequence[float]],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    score_is_spoof: bool = True,
) -> dict[str, Any]:
    """Two-level paired bootstrap 95% CI resampling BOTH seeds AND evaluation samples.

    Avoids the anti-conservative ~28% false-positive rate of seed-only bootstrap when
    n_seeds is small (e.g., 3 seeds). Uses matched seed pairs and identical sample indices
    for both models on every bootstrap draw.
    """
    y = _to_binary_labels(y_true)
    if len(scores_a_by_seed) != len(scores_b_by_seed) or len(scores_a_by_seed) == 0:
        raise ValueError("scores_a_by_seed and scores_b_by_seed must have matching non-zero length")
    sa = np.stack([_to_spoof_scores(s, score_is_spoof=score_is_spoof) for s in scores_a_by_seed], axis=0)
    sb = np.stack([_to_spoof_scores(s, score_is_spoof=score_is_spoof) for s in scores_b_by_seed], axis=0)
    if sa.shape != sb.shape or sa.shape[1] != len(y):
        raise ValueError("Score matrix shapes must match (n_seeds, len(y_true))")

    n_seeds, n_items = sa.shape
    per_seed_a = [roc_auc_exact(y, sa[i], score_is_spoof=True) for i in range(n_seeds)]
    per_seed_b = [roc_auc_exact(y, sb[i], score_is_spoof=True) for i in range(n_seeds)]
    per_seed_diff = [a - b for a, b in zip(per_seed_a, per_seed_b)]

    rng = np.random.default_rng(seed)
    boot_diffs: list[float] = []
    boot_a: list[float] = []
    boot_b: list[float] = []
    for _ in range(n_boot):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        i_idx = rng.integers(0, n_items, size=n_items)
        yb = y[i_idx]
        if len(np.unique(yb)) < 2:
            continue
        aucs_a = [roc_auc_exact(yb, sa[k, i_idx], score_is_spoof=True) for k in s_idx]
        aucs_b = [roc_auc_exact(yb, sb[k, i_idx], score_is_spoof=True) for k in s_idx]
        ma = float(np.mean(aucs_a))
        mb = float(np.mean(aucs_b))
        boot_a.append(ma)
        boot_b.append(mb)
        boot_diffs.append(ma - mb)

    lo, hi = np.quantile(boot_diffs, [0.025, 0.975])
    lo_a, hi_a = np.quantile(boot_a, [0.025, 0.975])
    lo_b, hi_b = np.quantile(boot_b, [0.025, 0.975])
    return {
        "n_seeds": int(n_seeds),
        "n_items": int(n_items),
        "n_boot_valid": int(len(boot_diffs)),
        "per_seed_auc_a": per_seed_a,
        "per_seed_auc_b": per_seed_b,
        "per_seed_diff": per_seed_diff,
        "mean_auc_a": float(np.mean(per_seed_a)),
        "sd_auc_a": float(np.std(per_seed_a, ddof=1)) if n_seeds > 1 else 0.0,
        "ci95_auc_a": [float(lo_a), float(hi_a)],
        "mean_auc_b": float(np.mean(per_seed_b)),
        "sd_auc_b": float(np.std(per_seed_b, ddof=1)) if n_seeds > 1 else 0.0,
        "ci95_auc_b": [float(lo_b), float(hi_b)],
        "mean_diff": float(np.mean(per_seed_diff)),
        "ci95_diff": [float(lo), float(hi)],
        "wins_a_over_b": int(sum(d > 0.0 for d in per_seed_diff)),
        "separates_from_zero": bool((lo > 0.0) or (hi < 0.0)),
    }


def measure_model_cost(
    model: Any,
    input_shape: tuple[int, ...] = (1, 3, 256, 256),
    *,
    warmup: int = 5,
    runs: int = 20,
    device: str = "cpu",
) -> dict[str, Any]:
    """Measure model parameter count, GFLOPs (PyTorch FlopCounterMode), and median latency."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    dev = torch.device(device)
    model = model.to(dev).eval()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    x = torch.randn(*input_shape, device=dev)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            _ = model(x)
        gflops = float(fc.get_total_flops()) / 1e9

        for _ in range(warmup):
            _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        times_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "device": str(dev),
        "input_shape": list(input_shape),
        "params": int(total_params),
        "trainable_params": int(trainable_params),
        "params_m": round(total_params / 1e6, 4),
        "trainable_params_m": round(trainable_params / 1e6, 4),
        "flops": int(fc.get_total_flops()),
        "gflops": round(gflops, 4),
        "median_ms_per_image": round(float(stats.median(times_ms)), 2),
        "mean_ms_per_image": round(float(stats.mean(times_ms)), 2),
    }


def summarize_crossdata_json(path: Path, threshold: float = 0.5) -> dict[str, Any]:
    """Run the unified 5-metric suite across every model/arm in a crossdata_results.json file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"]
    y_true = [0 if r["type"] == "live" else 1 for r in items]
    attack_types = [r["type"] for r in items]
    model_names = sorted(items[0]["scores"].keys())

    per_model: dict[str, Any] = {}
    arm_buckets: dict[str, list[tuple[int, str]]] = defaultdict(list)

    for name in model_names:
        scores = [float(r["scores"][name]) for r in items]
        per_model[name] = evaluate_predictions(
            y_true,
            scores,
            threshold=threshold,
            threshold_source=f"fixed_{threshold}",
            attack_types=attack_types,
            score_is_spoof=True,
            include_optimistic_test_eer=True,
        )
        # Group names like fsl_nuaa_best_s2022 -> arm fsl_nuaa_best, seed 2022
        if "_s" in name:
            arm_key, seed_part = name.rsplit("_s", 1)
            if seed_part.isdigit():
                arm_buckets[arm_key].append((int(seed_part), name))

    arms_summary: dict[str, Any] = {}
    for arm, entries in sorted(arm_buckets.items()):
        entries.sort()
        reps = [per_model[m] for _, m in entries]
        arms_summary[arm] = {
            "n_seeds": len(entries),
            "seeds": [s for s, _ in entries],
            "auc_mean": round(stats.mean(r["auc"] for r in reps), 4),
            "auc_sd": round(stats.stdev(r["auc"] for r in reps), 4) if len(reps) > 1 else 0.0,
            "hter_mean": round(stats.mean(r["hter"] for r in reps), 4),
            "tpr_at_fpr_5pct_mean": round(stats.mean(r["tpr_at_fpr_5pct"] for r in reps), 4),
            "tpr_at_fpr_1pct_mean": round(stats.mean(r["tpr_at_fpr_1pct"] for r in reps), 4),
            "bpcer_at_apcer_5pct_mean": round(stats.mean(r["bpcer_at_apcer_5pct"] for r in reps), 4),
            "bpcer_at_apcer_1pct_mean": round(stats.mean(r["bpcer_at_apcer_1pct"] for r in reps), 4),
            "bpcer_mean": round(stats.mean(r["iso_30107_3"]["bpcer"] for r in reps), 4),
            "pooled_apcer_mean": round(stats.mean(r["iso_30107_3"]["pooled_apcer"] for r in reps), 4),
            "worst_case_apcer_mean": round(stats.mean(r["iso_30107_3"]["worst_case_apcer"] for r in reps), 4),
            "iso_acer_mean": round(stats.mean(r["iso_30107_3"]["iso_acer"] for r in reps), 4),
            "worst_attack_types": sorted({t for r in reps for t in r["iso_30107_3"]["worst_attack_types"]}),
        }

    paired: dict[str, Any] = {}
    for variant in ("best", "final"):
        fsl_arm = f"fsl_nuaa_{variant}"
        erm_arm = f"erm_nuaa_{variant}"
        if fsl_arm in arm_buckets and erm_arm in arm_buckets:
            fsl_map = dict(arm_buckets[fsl_arm])
            erm_map = dict(arm_buckets[erm_arm])
            common = sorted(set(fsl_map) & set(erm_map))
            if common:
                paired[f"fsl_minus_erm_{variant}"] = {
                    "seeds": common,
                    "auc": paired_bootstrap_ci(
                        [per_model[fsl_map[s]]["auc"] for s in common],
                        [per_model[erm_map[s]]["auc"] for s in common],
                        higher_is_better=True,
                    ),
                    "iso_acer": paired_bootstrap_ci(
                        [per_model[fsl_map[s]]["iso_30107_3"]["iso_acer"] for s in common],
                        [per_model[erm_map[s]]["iso_30107_3"]["iso_acer"] for s in common],
                        higher_is_better=False,
                    ),
                }

    return {
        "source": str(path),
        "threshold": threshold,
        "arms": arms_summary,
        "paired": paired,
        "per_model": per_model,
    }


def _print_crossdata_table(summary: dict[str, Any]) -> None:
    print(f"Unified 5-metric summary ({summary['source']}, thr={summary['threshold']})")
    header = (
        f"{'Arm':<18} {'Seeds':>5} {'AUC':>7} {'HTER':>7} "
        f"{'TAR@5%':>7} {'TAR@1%':>7} {'BPCER20':>7} {'BPCER':>7} {'WorstAPCER':>10} {'ISO_ACER':>9}  WorstType"
    )
    print(header)
    print("-" * len(header))
    for arm, v in summary["arms"].items():
        wtypes = ",".join(v["worst_attack_types"])
        print(
            f"{arm:<18} {v['n_seeds']:>5} "
            f"{v['auc_mean']:>7.3f} {v['hter_mean']*100:>6.1f}% "
            f"{v['tpr_at_fpr_5pct_mean']*100:>6.1f}% {v['tpr_at_fpr_1pct_mean']*100:>6.1f}% "
            f"{v['bpcer_at_apcer_5pct_mean']*100:>6.1f}% "
            f"{v['bpcer_mean']*100:>6.1f}% {v['worst_case_apcer_mean']*100:>9.1f}% "
            f"{v['iso_acer_mean']*100:>8.1f}%  {wtypes}"
        )
    for k, pv in summary["paired"].items():
        auc_p = pv["auc"]
        print(
            f"[paired {k}] seeds={pv['seeds']} "
            f"dAUC={auc_p['mean_diff']:+.3f} 95%CI=[{auc_p['ci95'][0]:+.3f}, {auc_p['ci95'][1]:+.3f}] "
            f"wins={auc_p['wins_a_over_b']}/{auc_p['n_pairs']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified 5-metric FAS evaluator.")
    ap.add_argument("--crossdata", type=Path, help="Path to crossdata_results.json")
    ap.add_argument("--threshold", type=float, default=0.5, help="Operating threshold (default 0.5)")
    ap.add_argument("--json-out", type=Path, help="Optional path to save full JSON summary")
    ap.add_argument("--plot-dir", type=Path, help="Optional directory to export ROC and DET PNG curves")
    args = ap.parse_args(argv)
    if not args.crossdata:
        ap.error("--crossdata is required when invoked from CLI")
    summary = summarize_crossdata_json(args.crossdata, threshold=args.threshold)
    _print_crossdata_table(summary)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved JSON summary to {args.json_out}")
    if args.plot_dir:
        if __package__:
            from .plots import plot_crossdata_curves
        else:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from plots import plot_crossdata_curves

        plotted = plot_crossdata_curves(args.crossdata, args.plot_dir)
        for key, out_path in plotted.items():
            print(f"Saved {key} plot to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
