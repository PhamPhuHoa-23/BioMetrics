"""Unit tests for seminar2/data/synthaspoof.py (zero-unzip identity-safe loader)."""
from __future__ import annotations

import io
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from seminar2.data.synthaspoof import (
    SynthASpoofZipDataset,
    compute_species_balanced_weights,
    crop_face_square,
    index_synthaspoof_zip,
    inspect_archive,
    load_face_boxes,
    split_by_identity,
)


def _make_fake_synthaspoof_zip(path: Path, n_ids: int = 30) -> Path:
    from PIL import Image

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        # Inject macOS junk that must be stripped cleanly
        zf.writestr("__MACOSX/SynthASpoof/BonaFide/._img000001.png", b"junk")
        zf.writestr("SynthASpoof/.DS_Store", b"junk")

        for i in range(n_ids):
            stem = f"img{i:06d}.png"
            # Deterministic tiny RGB PNG
            arr = np.full((64, 48, 3), (i * 7) % 255, dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            png_bytes = buf.getvalue()

            zf.writestr(f"SynthASpoof/BonaFide/{stem}", png_bytes)
            zf.writestr(f"SynthASpoof/PAs/Webcam_ReplayAttack/{stem}", png_bytes)
            zf.writestr(f"SynthASpoof/PAs/Samsung_ReplayAttack/{stem}", png_bytes)
            zf.writestr(f"SynthASpoof/PAs/iPad_ReplayAttack/{stem}", png_bytes)
            if i % 3 == 0:  # Minority PrintAttack class (like real 3.8k vs 25k)
                zf.writestr(f"SynthASpoof/PAs/PrintAttack/{stem}", png_bytes)
    return path


def test_index_strips_junk_and_verifies_zip_stored(tmp_path: Path):
    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=12)
    records, meta = index_synthaspoof_zip(zp)
    # 12 * 4 + 4 PrintAttack = 52 real images
    assert meta["n_records"] == 52
    assert meta["n_unique_identities"] == 12
    assert meta["skipped_junk"] == 2
    assert meta["all_zip_stored"] is True
    assert meta["species_counts"]["bonafide"] == 12
    assert meta["species_counts"]["print"] == 4


def test_split_by_identity_has_zero_leakage_and_stratifies_print(tmp_path: Path):
    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=30)
    records, _ = index_synthaspoof_zip(zp)
    train_recs, dev_recs = split_by_identity(records, val_ratio=0.2, seed=2022)

    train_ids = {r.identity_id for r in train_recs}
    dev_ids = {r.identity_id for r in dev_recs}
    assert len(train_ids) > 0 and len(dev_ids) > 0
    assert train_ids.isdisjoint(dev_ids)

    # PrintAttack must appear in BOTH train and dev
    train_sp = Counter(r.species for r in train_recs)
    dev_sp = Counter(r.species for r in dev_recs)
    assert train_sp["print"] > 0 and dev_sp["print"] > 0
    assert train_sp["bonafide"] > 0 and dev_sp["bonafide"] > 0


def test_split_train_dev_test_by_identity_70_15_15(tmp_path: Path):
    from seminar2.data.synthaspoof import split_train_dev_test_by_identity

    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=60)
    records, _ = index_synthaspoof_zip(zp)
    tr, dv, te = split_train_dev_test_by_identity(records, train_ratio=0.70, dev_ratio=0.15, test_ratio=0.15, seed=2022)

    tr_ids = {r.identity_id for r in tr}
    dv_ids = {r.identity_id for r in dv}
    te_ids = {r.identity_id for r in te}
    assert len(tr_ids) > 0 and len(dv_ids) > 0 and len(te_ids) > 0
    assert tr_ids.isdisjoint(dv_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert dv_ids.isdisjoint(te_ids)
    assert len(tr) + len(dv) + len(te) == len(records)
    for split_recs in (tr, dv, te):
        sp = Counter(r.species for r in split_recs)
        assert sp["bonafide"] > 0 and sp["print"] > 0


def test_species_balanced_weights_equalize_live_and_spoof_species(tmp_path: Path):
    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=30)
    records, _ = index_synthaspoof_zip(zp)
    w = compute_species_balanced_weights(records)
    by_sp = {}
    for rec, wi in zip(records, w):
        by_sp[rec.species] = by_sp.get(rec.species, 0.0) + float(wi)
    assert pytest.approx(by_sp["bonafide"], abs=1e-9) == 0.5
    for sp in ("replay_webcam", "replay_samsung", "replay_ipad", "print"):
        assert pytest.approx(by_sp[sp], abs=1e-9) == 0.125


def test_dataset_and_inspect_archive_with_pytorch_dataloader(tmp_path: Path):
    torch = pytest.importorskip("torch")
    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=18)
    report = inspect_archive(zp, sample_n=20, val_ratio=0.2, bench_workers=0, bench_batches=3, batch_size=8)
    assert report["split"]["identity_overlap"] == 0
    assert report["sample_decode"]["corrupt_count"] == 0
    assert report["dataloader_bench"]["tensor_shape"] == [8, 3, 256, 256]

    records, _ = index_synthaspoof_zip(zp)
    ds = SynthASpoofZipDataset(zp, records[:4], image_size=256, normalize_minus_one_to_one=True)
    x, y = ds[0]
    assert isinstance(x, torch.Tensor)
    assert tuple(x.shape) == (3, 256, 256)
    assert -1.01 <= float(x.min()) and float(x.max()) <= 1.01
    assert y in (0, 1)
    ds.close()


def test_mtcnn_square_crop_1_3x_and_box_cache_filtering(tmp_path: Path):
    import gzip
    import json

    torch = pytest.importorskip("torch")
    # 100x100 image, face box [30, 30, 70, 70] -> side 40, scaled 1.3 => side 52 -> [24:76, 24:76]
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    rgb[24:76, 24:76] = 200
    cropped = crop_face_square(rgb, [30.0, 30.0, 70.0, 70.0], scale=1.3)
    assert cropped.shape == (52, 52, 3)
    assert int(cropped.min()) == 200

    # Tight scale=1.0 ablation
    tight = crop_face_square(rgb, [30.0, 30.0, 70.0, 70.0], scale=1.0)
    assert tight.shape == (40, 40, 3)

    # Box cache (.json.gz) drops missing-face entries cleanly and crops on the fly
    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=6)
    records, _ = index_synthaspoof_zip(zp)
    boxes = {r.member: ([8.0, 8.0, 40.0, 56.0] if i % 2 == 0 else None) for i, r in enumerate(records)}
    box_file = tmp_path / "boxes.json.gz"
    with gzip.open(box_file, "wt", encoding="utf-8") as fh:
        json.dump({"boxes": boxes}, fh)

    loaded = load_face_boxes(box_file)
    assert len(loaded) == len(records)

    ds = SynthASpoofZipDataset(zp, records, image_size=256, boxes_path=box_file, crop_scale=1.3, drop_missing_faces=True)
    assert len(ds) == sum(1 for v in boxes.values() if v is not None)
    x, _y = ds[0]
    assert isinstance(x, torch.Tensor) and tuple(x.shape) == (3, 256, 256)
    ds.close()


def test_batched_precompute_boxes_and_fta_summary(tmp_path: Path):
    from seminar2.data.precompute_synthaspoof_boxes import precompute_boxes

    zp = _make_fake_synthaspoof_zip(tmp_path / "SynthASpoof.zip", n_ids=6)
    out_gz = tmp_path / "boxes_out.json.gz"

    class _DummyBatchedMTCNN:
        def __init__(self) -> None:
            self.batch_calls = 0

        def detect(self, inp):
            if isinstance(inp, list):
                self.batch_calls += 1
                boxes = [
                    (np.array([[10.0, 10.0, 38.0, 50.0]]) if idx % 4 != 0 else None)
                    for idx in range(len(inp))
                ]
                probs = [(np.array([0.99]) if b is not None else None) for b in boxes]
                return boxes, probs
            return np.array([[10.0, 10.0, 38.0, 50.0]]), np.array([0.99])

    dummy = _DummyBatchedMTCNN()
    summary = precompute_boxes(
        zp,
        out_gz,
        device="cpu",
        batch_size=8,
        checkpoint_every=100,
        detector=dummy,
    )
    assert dummy.batch_calls >= 3
    assert summary["total_records"] == 26
    assert summary["detected"] + summary["no_face"] == 26
    assert summary["no_face"] > 0
    assert "bonafide" in summary["fta_by_species"]
    assert "print" in summary["fta_by_species"]
    assert out_gz.exists()
    loaded = load_face_boxes(out_gz)
    assert len(loaded) == 26

