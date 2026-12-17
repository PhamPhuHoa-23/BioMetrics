"""Fast unit tests for Lane Nguyen (N1 - N3) scripts (no external datasets required)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.eval.metrics import roc_auc_exact  # noqa: E402
from seminar2.lanes.nguyen.check_boxes import verify_boxes  # noqa: E402
from seminar2.lanes.nguyen.eval_nuaa_and_crossdata import (  # noqa: E402
    CKPT_MAP,
    _roc_auc_rankdata,
    fsl_forward_bs1_exact_batched,
)


def test_ckpt_map_has_all_30_release_checkpoints() -> None:
    assert len(CKPT_MAP) == 30
    model_ids = [row[0] for row in CKPT_MAP]
    files = [row[1] for row in CKPT_MAP]
    assert len(set(model_ids)) == 30
    assert len(set(files)) == 30
    arms = {row[4] for row in CKPT_MAP}
    assert arms == {"fsl_best", "fsl_final", "erm_best", "erm_final", "fslk4_best", "fslk4_final"}


def test_fsl_batched_per_sample_matches_official_bs1() -> None:
    ud_repo = REPO_ROOT / "docs" / "UniDefense"
    if not (ud_repo / "model" / "fsl.py").is_file():
        return
    import sys

    if str(ud_repo) not in sys.path:
        sys.path.insert(0, str(ud_repo))
    from model.fsl import FSL  # type: ignore

    torch.manual_seed(0)
    m = FSL(num_classes=2, mid_depth=256, drop_rate=0.5, freq_norm="ortho", patch_size=16, mc_steps=3, pretrained=None)
    m.eval()
    x = torch.randn(4, 3, 256, 256)
    with torch.no_grad():
        batched = fsl_forward_bs1_exact_batched(m, x)
        single = torch.cat([m(x[i : i + 1])["cls_out"] for i in range(4)], dim=0)
    max_diff = float((batched - single).abs().max().item())
    assert max_diff < 1e-5, f"Batched per-sample SIM diverged from bs=1: {max_diff}"


def test_verify_boxes_passes_on_synthetic_boxes(tmp_path: Path) -> None:
    species_dirs = [
        ("BonaFide", 10),
        ("PAs/PrintAttack", 10),
        ("PAs/Webcam_ReplayAttack", 10),
        ("PAs/Samsung_ReplayAttack", 10),
        ("PAs/Ipad_ReplayAttack", 10),
    ]
    boxes: dict[str, list[float] | None] = {}
    idx = 0
    for dname, count in species_dirs:
        for k in range(count):
            member = f"SynthASpoof/{dname}/img{idx:05d}.png"
            boxes[member] = None if (dname == "BonaFide" and k == 0) else [20.0, 20.0, 180.0, 180.0]
            idx += 1
    bp = tmp_path / "boxes.json"
    bp.write_text(json.dumps({"boxes": boxes}), encoding="utf-8")

    report, logs = verify_boxes(bp, expected_keys=len(boxes))
    assert report["status"] == "PASS"
    assert report["loaded_keys"] == len(boxes)
    assert report["no_face_count"] == 1
    assert report["split_70_15_15"]["identity_overlap"] == 0
    assert any("ALL CHECKS PASSED" in line for line in logs)


def test_rankdata_auc_matches_exact_with_ties() -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=200, dtype=np.int64)
    # Rounded scores introduce deliberate ties to verify average-rank parity
    s = np.round(rng.random(200), 2)
    a = _roc_auc_rankdata(y, s)
    b = roc_auc_exact(y.tolist(), s.tolist(), score_is_spoof=True)
    assert abs(a - b) < 1e-12, f"rankdata AUC diverged from roc_auc_exact: {a} vs {b}"
