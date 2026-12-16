"""End-to-end smoke unit tests for seminar2/train_synthaspoof.py (70/15/15 + mandatory boxes + aggregation)."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("albumentations")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from seminar2.data.synthaspoof import index_synthaspoof_zip
from seminar2.data.test_synthaspoof import _make_fake_synthaspoof_zip
from seminar2.eval.aggregate_runs import aggregate_runs
from seminar2.train_synthaspoof import build_argparser, train_and_evaluate


@pytest.mark.parametrize("model_name", ["erm", "fsl_core", "fsl_ablation_base", "fsl_improved"])
def test_train_synthaspoof_70_15_15_with_mandatory_boxes(tmp_path: Path, model_name: str):
    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=18)
    records, _ = index_synthaspoof_zip(zp)
    boxes_path = tmp_path / "boxes.json.gz"
    boxes = {r.member: [6.0, 6.0, 42.0, 56.0] for r in records}
    with gzip.open(boxes_path, "wt", encoding="utf-8") as fh:
        json.dump({"boxes": boxes}, fh)

    out_dir = tmp_path / f"out_{model_name}"
    args = build_argparser().parse_args(
        [
            "--model",
            model_name,
            "--zip",
            str(zp),
            "--boxes",
            str(boxes_path),
            "--require-boxes",
            "--expected-box-keys",
            str(len(records)),
            "--out-dir",
            str(out_dir),
            "--steps",
            "2",
            "--val-every",
            "2",
            "--log-every",
            "1",
            "--batch-size",
            "4",
            "--eval-batch-size",
            "8",
            "--max-dev-samples",
            "20",
            "--workers",
            "0",
            "--device",
            "cpu",
            "--seed",
            "2022",
        ]
    )
    summary = train_and_evaluate(args)
    assert summary["model"] == model_name
    assert summary["primary_checkpoint"] == "final"
    assert summary["fta"]["boxes_used"] is True
    assert summary["fta"]["box_key_count"] == len(records)
    assert summary["train_images"] > 0 and summary["dev_images"] > 0 and summary["test_images"] > 0
    assert (out_dir / "results.json").exists()
    assert (out_dir / "predictions.json.gz").exists()
    assert (out_dir / f"{model_name}_best_s2022.pt").exists()
    assert (out_dir / f"{model_name}_final_s2022.pt").exists()
    assert (out_dir / "plots" / f"roc_test_{model_name}_s2022.png").exists()
    assert (out_dir / "plots" / f"det_test_{model_name}_s2022.png").exists()

    for ckpt_tag in ("final", "best_dev"):
        rep = summary["checkpoints"][ckpt_tag]["test_report"]
        assert 0.0 <= rep["auc"] <= 1.0
        assert 0.0 <= rep["hter"] <= 1.0
        assert "worst_case_apcer" in rep["iso_30107_3"]


def test_require_boxes_and_key_count_guard_fail_loudly(tmp_path: Path):
    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=12)
    records, _ = index_synthaspoof_zip(zp)

    # Missing boxes with --require-boxes must fail
    args_missing = build_argparser().parse_args(
        ["--zip", str(zp), "--require-boxes", "--out-dir", str(tmp_path / "m"), "--steps", "1", "--val-every", "1", "--batch-size", "4", "--workers", "0", "--device", "cpu"]
    )
    with pytest.raises(ValueError, match="require-boxes"):
        train_and_evaluate(args_missing)

    # Truncated box file must fail when --expected-box-keys is set
    trunc_path = tmp_path / "trunc.json.gz"
    with gzip.open(trunc_path, "wt", encoding="utf-8") as fh:
        json.dump({"boxes": {records[0].member: [4.0, 4.0, 40.0, 50.0]}}, fh)
    args_trunc = build_argparser().parse_args(
        ["--zip", str(zp), "--boxes", str(trunc_path), "--expected-box-keys", str(len(records)), "--out-dir", str(tmp_path / "t"), "--steps", "1", "--val-every", "1", "--batch-size", "4", "--workers", "0", "--device", "cpu"]
    )
    with pytest.raises(ValueError, match="mismatch"):
        train_and_evaluate(args_trunc)


def test_aggregate_runs_two_level_cluster_bootstrap(tmp_path: Path):
    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=18)
    run_dirs = []
    for m in ("erm", "fsl_core"):
        for seed in (2022, 2023):
            od = tmp_path / f"{m}_s{seed}"
            args = build_argparser().parse_args(
                [
                    "--model", m, "--zip", str(zp), "--out-dir", str(od),
                    "--steps", "1", "--val-every", "1", "--batch-size", "4",
                    "--eval-batch-size", "8", "--workers", "0", "--device", "cpu", "--seed", str(seed),
                ]
            )
            train_and_evaluate(args)
            run_dirs.append(od)

    agg = aggregate_runs(run_dirs, checkpoint="final", split="test", plot_dir=tmp_path / "agg_plots")
    assert set(agg["models"].keys()) == {"erm", "fsl_core"}
    assert "erm_minus_fsl_core" in agg["paired_two_level_bootstrap"]
    pair = agg["paired_two_level_bootstrap"]["erm_minus_fsl_core"]
    assert pair["n_seeds"] == 2
    assert len(pair["ci95_diff"]) == 2
    assert (tmp_path / "agg_plots" / "roc_test_final.png").exists()
    assert (tmp_path / "agg_plots" / "det_test_final.png").exists()
