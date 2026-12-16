"""Unified 5-metric evaluation suite for Face Anti-Spoofing (Seminar 2 / Final Project)."""
from .metrics import (
    evaluate_predictions,
    measure_model_cost,
    paired_bootstrap_ci,
    paired_cluster_bootstrap_ci,
    roc_auc_exact,
    select_dev_threshold,
    tpr_at_fpr_strict,
)
from .plots import (
    compute_roc_det_curves,
    plot_crossdata_curves,
    plot_det_curves,
    plot_roc_curves,
)

__all__ = [
    "compute_roc_det_curves",
    "evaluate_predictions",
    "measure_model_cost",
    "paired_bootstrap_ci",
    "paired_cluster_bootstrap_ci",
    "plot_crossdata_curves",
    "plot_det_curves",
    "plot_roc_curves",
    "roc_auc_exact",
    "select_dev_threshold",
    "tpr_at_fpr_strict",
]
