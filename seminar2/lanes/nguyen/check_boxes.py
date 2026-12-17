"""N1: Verify precomputed MTCNN 1.3x face boxes (103,797 keys) and loader `--require-boxes` contract.

Checks performed:
  1. Load boxes file via `seminar2.data.synthaspoof.load_face_boxes` and record SHA-256.
  2. Assert exact key count (`--expected-keys`, default 103,797) and valid schema:
     every key parses via `parse_member_metadata()` into a valid SynthASpoof SampleRecord,
     and every non-null box is a finite 4-float [x1, y1, x2, y2] with x2 > x1 and y2 > y1.
  3. Report ISO/IEC 19795-1 Failure-to-Acquire (FTA) overall and per attack species,
     and verify 70/15/15 identity-disjoint split (`seed=2022`) has 0 identity leakage.
  4. Verify `SynthASpoofZipDataset` (`crop_scale=1.3`, `drop_missing_faces=True`) and
     `seminar2/train_synthaspoof.py --require-boxes --expected-box-keys ...` end-to-end,
     plus negative checks ensuring `--require-boxes` fails loudly on missing/mismatched boxes.

Usage:
  python seminar2/lanes/nguyen/check_boxes.py --boxes path/to/synthaspoof_mtcnn_boxes.json.gz
  python seminar2/lanes/nguyen/check_boxes.py --boxes path/to/boxes.json.gz --zip path/to/SynthASpoof.zip
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.data.synthaspoof import (  # noqa: E402
    SampleRecord,
    SynthASpoofZipDataset,
    index_synthaspoof_zip,
    load_face_boxes,
    parse_member_metadata,
    split_train_dev_test_by_identity,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_synthetic_subset_zip(
    out_zip: Path,
    out_boxes: Path,
    boxes: dict[str, list[float] | None],
    records: Sequence[SampleRecord],
) -> tuple[int, int]:
    """Create a small SynthASpoof-layout zip using real member keys across all 5 species + 1 None box."""
    by_sp: dict[str, list[SampleRecord]] = {}
    null_rec: SampleRecord | None = None
    for r in records:
        if boxes.get(r.member) is None:
            if null_rec is None:
                null_rec = r
            continue
        by_sp.setdefault(r.species, []).append(r)

    chosen: list[SampleRecord] = []
    # Pick 8 distinct identities per species (guarantees >=1 valid live & spoof in train/dev/test)
    used_ids: set[str] = set()
    for sp in sorted(by_sp):
        picked = 0
        for r in by_sp[sp]:
            if r.identity_id not in used_ids:
                chosen.append(r)
                used_ids.add(r.identity_id)
                picked += 1
                if picked >= 8:
                    break
    if null_rec is not None and null_rec.member not in {r.member for r in chosen}:
        chosen.append(null_rec)

    subset_boxes: dict[str, list[float] | None] = {}
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx, rec in enumerate(chosen):
            box = boxes[rec.member]
            # Size synthetic image large enough to contain real bounding box coordinates
            if box is not None:
                w = max(256, int(math.ceil(box[2])) + 32)
                h = max(256, int(math.ceil(box[3])) + 32)
            else:
                w, h = 256, 256
            w, h = min(w, 1024), min(h, 1024)
            arr = np.full((h, w, 3), fill_value=(40 + (idx * 7) % 180), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            zf.writestr(rec.member, buf.getvalue())
            if box is not None and (box[2] > w or box[3] > h):
                sx, sy = w / max(box[2] + 8.0, 1.0), h / max(box[3] + 8.0, 1.0)
                subset_boxes[rec.member] = [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]
            else:
                subset_boxes[rec.member] = box

    out_boxes.write_text(json.dumps({"boxes": subset_boxes}, indent=1), encoding="utf-8")
    n_null = sum(1 for v in subset_boxes.values() if v is None)
    return len(subset_boxes), n_null


def verify_boxes(
    boxes_path: Path,
    *,
    expected_keys: int = 103797,
    zip_path: Path | None = None,
    split_seed: int = 2022,
) -> tuple[dict[str, Any], list[str]]:
    logs: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        logs.append(msg)

    t0 = time.perf_counter()
    if not boxes_path.is_file():
        raise FileNotFoundError(f"Boxes file not found: {boxes_path}")

    sha = _sha256_file(boxes_path)
    size_bytes = boxes_path.stat().st_size
    log(f"[N1] boxes_file={boxes_path.name} size_bytes={size_bytes} sha256={sha}")

    boxes = load_face_boxes(boxes_path)
    n_keys = len(boxes)
    log(f"[N1] loaded_keys={n_keys} expected_keys={expected_keys}")
    if n_keys != expected_keys:
        raise AssertionError(f"Expected {expected_keys} box keys, got {n_keys}")

    records: list[SampleRecord] = []
    unparsed: list[str] = []
    invalid_boxes: list[str] = []
    species_total: Counter[str] = Counter()
    species_no_face: Counter[str] = Counter()
    n_detected = 0
    n_no_face = 0

    for member in sorted(boxes):
        rec = parse_member_metadata(member)
        if rec is None:
            unparsed.append(member)
            continue
        records.append(rec)
        species_total[rec.species] += 1
        box = boxes[member]
        if box is None:
            n_no_face += 1
            species_no_face[rec.species] += 1
        else:
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                invalid_boxes.append(f"{member}: bad length")
                continue
            vals = [float(v) for v in box]
            if not all(math.isfinite(v) for v in vals) or vals[2] <= vals[0] or vals[3] <= vals[1]:
                invalid_boxes.append(f"{member}: invalid coords {vals}")
                continue
            n_detected += 1

    if unparsed:
        raise AssertionError(f"Found {len(unparsed)} unparseable keys, e.g. {unparsed[:3]}")
    if invalid_boxes:
        raise AssertionError(f"Found {len(invalid_boxes)} invalid boxes, e.g. {invalid_boxes[:3]}")

    unique_ids = len({r.identity_id for r in records})
    fta_pct = round(100.0 * n_no_face / max(1, n_keys), 4)
    per_species_fta = {
        sp: {
            "total": species_total[sp],
            "detected": species_total[sp] - species_no_face[sp],
            "no_face": species_no_face[sp],
            "fta_pct": round(100.0 * species_no_face[sp] / max(1, species_total[sp]), 4),
        }
        for sp in sorted(species_total)
    }
    log(
        f"[N1] valid_records={len(records)} unique_ids={unique_ids} "
        f"detected={n_detected} ({100.0 * n_detected / n_keys:.3f}%) "
        f"no_face={n_no_face} (ISO FTA={fta_pct:.4f}%)"
    )
    for sp, info in per_species_fta.items():
        log(
            f"     species={sp:<15} total={info['total']:>5} "
            f"detected={info['detected']:>5} no_face={info['no_face']:>2} fta={info['fta_pct']:.4f}%"
        )

    # Verify 70/15/15 identity-disjoint split across all 103,797 records
    tr, dv, te = split_train_dev_test_by_identity(records, train_ratio=0.70, dev_ratio=0.15, test_ratio=0.15, seed=split_seed)
    tr_ids, dv_ids, te_ids = ({r.identity_id for r in s} for s in (tr, dv, te))
    assert tr_ids.isdisjoint(dv_ids) and tr_ids.isdisjoint(te_ids) and dv_ids.isdisjoint(te_ids)
    split_info = {
        "split_seed": split_seed,
        "train_raw": len(tr),
        "train_after_fta": sum(1 for r in tr if boxes[r.member] is not None),
        "train_ids": len(tr_ids),
        "dev_raw": len(dv),
        "dev_after_fta": sum(1 for r in dv if boxes[r.member] is not None),
        "dev_ids": len(dv_ids),
        "test_raw": len(te),
        "test_after_fta": sum(1 for r in te if boxes[r.member] is not None),
        "test_ids": len(te_ids),
        "identity_overlap": 0,
    }
    log(
        f"[N1] split 70/15/15 (seed={split_seed}, overlap=0): "
        f"train={split_info['train_after_fta']}/{split_info['train_raw']} ({split_info['train_ids']} IDs), "
        f"dev={split_info['dev_after_fta']}/{split_info['dev_raw']} ({split_info['dev_ids']} IDs), "
        f"test={split_info['test_after_fta']}/{split_info['test_raw']} ({split_info['test_ids']} IDs)"
    )

    # Loader + `--require-boxes` verification
    zip_mode = "real_zip" if (zip_path is not None and zip_path.is_file()) else "synthetic_subset_from_real_keys"
    loader_check: dict[str, Any] = {"mode": zip_mode}

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        if zip_mode == "real_zip":
            assert zip_path is not None
            z_records, z_meta = index_synthaspoof_zip(zip_path)
            z_keys = {r.member for r in z_records}
            b_keys = set(boxes.keys())
            missing_in_boxes = len(z_keys - b_keys)
            extra_in_boxes = len(b_keys - z_keys)
            if missing_in_boxes != 0 or extra_in_boxes != 0:
                raise AssertionError(f"Zip/box key mismatch: missing={missing_in_boxes}, extra={extra_in_boxes}")
            ds = SynthASpoofZipDataset(
                zip_path,
                z_records[:32],
                image_size=256,
                face_boxes=boxes,
                crop_scale=1.3,
                drop_missing_faces=True,
                return_metadata=True,
            )
            sample_img, sample_lbl, sample_sp, sample_id = ds[0]
            ds.close()
            loader_check.update({
                "zip_records": len(z_records),
                "missing_in_boxes": missing_in_boxes,
                "extra_in_boxes": extra_in_boxes,
                "sample_shape": list(sample_img.shape),
                "sample_min": round(float(sample_img.min()), 4),
                "sample_max": round(float(sample_img.max()), 4),
            })
            run_zip = zip_path
            run_boxes = boxes_path
            run_expected = expected_keys
        else:
            run_zip = td_p / "SynthASpoof.zip"
            run_boxes = td_p / "subset_boxes.json"
            n_sub, n_sub_null = _build_synthetic_subset_zip(run_zip, run_boxes, boxes, records)
            sub_records, _ = index_synthaspoof_zip(run_zip)
            sub_boxes = load_face_boxes(run_boxes)
            ds = SynthASpoofZipDataset(
                run_zip,
                sub_records,
                image_size=256,
                face_boxes=sub_boxes,
                crop_scale=1.3,
                drop_missing_faces=True,
                return_metadata=True,
            )
            assert len(ds) == n_sub - n_sub_null, f"drop_missing_faces failed: {len(ds)} vs {n_sub - n_sub_null}"
            sample_img, sample_lbl, sample_sp, sample_id = ds[0]
            assert tuple(sample_img.shape) == (3, 256, 256)
            assert float(sample_img.min()) >= -1.0001 and float(sample_img.max()) <= 1.0001
            ds.close()
            loader_check.update({
                "subset_keys_tested": n_sub,
                "subset_null_dropped": n_sub_null,
                "dataset_len_after_drop": len(ds),
                "sample_shape": list(sample_img.shape),
                "sample_min": round(float(sample_img.min()), 4),
                "sample_max": round(float(sample_img.max()), 4),
            })
            run_expected = n_sub

        log(
            f"[N1] SynthASpoofZipDataset ({zip_mode}): shape={loader_check['sample_shape']} "
            f"range=[{loader_check['sample_min']}, {loader_check['sample_max']}] PASS"
        )

        # Positive CLI test: train_synthaspoof.py --require-boxes --expected-box-keys ...
        smoke_out = td_p / "smoke_out"
        pos_cmd = [
            sys.executable,
            str(REPO_ROOT / "seminar2" / "train_synthaspoof.py"),
            "--model", "erm",
            "--zip", str(run_zip),
            "--boxes", str(run_boxes),
            "--require-boxes",
            "--expected-box-keys", str(run_expected),
            "--steps", "1",
            "--val-every", "1",
            "--log-every", "1",
            "--batch-size", "4",
            "--eval-batch-size", "8",
            "--max-dev-samples", "16",
            "--max-test-samples", "16",
            "--workers", "0",
            "--device", "cpu",
            "--out-dir", str(smoke_out),
        ]
        pos = subprocess.run(pos_cmd, capture_output=True, text=True, timeout=180)
        if pos.returncode != 0:
            raise RuntimeError(f"--require-boxes positive CLI test failed (rc={pos.returncode}):\n{pos.stderr[-1200:]}")
        pos_res = json.loads((smoke_out / "results.json").read_text(encoding="utf-8"))
        assert pos_res["fta"]["boxes_used"] is True
        assert pos_res["fta"]["box_key_count"] == run_expected
        loader_check["require_boxes_positive_cli_rc"] = pos.returncode
        loader_check["require_boxes_boxes_used"] = pos_res["fta"]["boxes_used"]
        log(f"[N1] CLI --require-boxes (valid boxes, keys={run_expected}): rc=0 boxes_used=True PASS")

        # Negative CLI test 1: --require-boxes without --boxes MUST fail loudly
        neg1_cmd = [
            sys.executable,
            str(REPO_ROOT / "seminar2" / "train_synthaspoof.py"),
            "--model", "erm",
            "--zip", str(run_zip),
            "--require-boxes",
            "--steps", "1",
            "--device", "cpu",
            "--out-dir", str(td_p / "neg1"),
        ]
        neg1 = subprocess.run(neg1_cmd, capture_output=True, text=True, timeout=60)
        if neg1.returncode == 0:
            raise AssertionError("--require-boxes without --boxes unexpectedly succeeded!")
        loader_check["require_boxes_missing_fail_rc"] = neg1.returncode
        log(f"[N1] CLI --require-boxes (missing --boxes): rejected cleanly rc={neg1.returncode} PASS")

        # Negative CLI test 2: --expected-box-keys mismatch MUST fail loudly
        neg2_cmd = [
            sys.executable,
            str(REPO_ROOT / "seminar2" / "train_synthaspoof.py"),
            "--model", "erm",
            "--zip", str(run_zip),
            "--boxes", str(run_boxes),
            "--require-boxes",
            "--expected-box-keys", str(run_expected + 1),
            "--steps", "1",
            "--device", "cpu",
            "--out-dir", str(td_p / "neg2"),
        ]
        neg2 = subprocess.run(neg2_cmd, capture_output=True, text=True, timeout=60)
        if neg2.returncode == 0:
            raise AssertionError("--expected-box-keys mismatch unexpectedly succeeded!")
        loader_check["expected_keys_mismatch_fail_rc"] = neg2.returncode
        log(f"[N1] CLI --expected-box-keys mismatch: rejected cleanly rc={neg2.returncode} PASS")

    elapsed = round(time.perf_counter() - t0, 2)
    log(f"[N1] ALL CHECKS PASSED in {elapsed:.2f}s (0 errors)")

    report = {
        "status": "PASS",
        "boxes_filename": boxes_path.name,
        "boxes_size_bytes": size_bytes,
        "boxes_sha256": sha,
        "expected_keys": expected_keys,
        "loaded_keys": n_keys,
        "valid_records": len(records),
        "unique_identities": unique_ids,
        "detected_faces": n_detected,
        "no_face_count": n_no_face,
        "fta_pct": fta_pct,
        "per_species_fta": per_species_fta,
        "split_70_15_15": split_info,
        "loader_verification": loader_check,
        "elapsed_seconds": elapsed,
    }
    return report, logs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="N1: Verify SynthASpoof MTCNN face boxes & --require-boxes loader.")
    ap.add_argument("--boxes", type=Path, required=True, help="Path to synthaspoof_mtcnn_boxes.json.gz or .json")
    ap.add_argument("--expected-keys", type=int, default=103797)
    ap.add_argument("--zip", type=Path, default=None, help="Optional path to real SynthASpoof.zip")
    ap.add_argument("--split-seed", type=int, default=2022)
    ap.add_argument("--log-out", type=Path, default=Path("seminar2/lanes/nguyen/box_check.log"))
    ap.add_argument("--json-out", type=Path, default=Path("seminar2/lanes/nguyen/box_check.json"))
    args = ap.parse_args(argv)

    report, logs = verify_boxes(
        args.boxes,
        expected_keys=args.expected_keys,
        zip_path=args.zip,
        split_seed=args.split_seed,
    )
    args.log_out.parent.mkdir(parents=True, exist_ok=True)
    args.log_out.write_text("\n".join(logs) + "\n", encoding="utf-8")
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
