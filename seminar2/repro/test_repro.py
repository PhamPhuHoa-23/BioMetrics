"""Fast checks for the reproducibility helpers (the full smoke run is a script, not a unit test)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from seminar2.data.synthaspoof import index_synthaspoof_zip, split_train_dev_test_by_identity  # noqa: E402
from seminar2.repro.run_smoke_e2e import write_synthetic_zip  # noqa: E402


def test_synthetic_zip_has_synthaspoof_layout_and_is_deterministic(tmp_path: Path):
    c1 = write_synthetic_zip(tmp_path / "a" / "SynthASpoof.zip", n_ids=9, size=32, seed=1)
    c2 = write_synthetic_zip(tmp_path / "b" / "SynthASpoof.zip", n_ids=9, size=32, seed=1)
    assert c1 == c2 == {"bonafide": 9, "replay_webcam": 9, "replay_samsung": 9, "replay_ipad": 9, "print": 3}
    assert (tmp_path / "a" / "SynthASpoof.zip").read_bytes() == (tmp_path / "b" / "SynthASpoof.zip").read_bytes()
    records, meta = index_synthaspoof_zip(tmp_path / "a" / "SynthASpoof.zip")
    assert meta["n_records"] == 39 and meta["n_unique_identities"] == 9 and meta["all_zip_stored"]
    tr, dv, te = split_train_dev_test_by_identity(records, train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15, seed=2022)
    ids = [{r.identity_id for r in s} for s in (tr, dv, te)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
