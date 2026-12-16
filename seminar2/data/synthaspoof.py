"""Zero-unzip, identity-disjoint PyTorch loader for SynthASpoof (CVPRW 2023).

Why this module exists:
  1. Identity-leakage prevention: SynthASpoof reuses the exact same synthetic
     identity stem (e.g. `img238724.png`) across `BonaFide/` and multiple
     `PAs/<attack>/` folders. A naive random image split leaks identical faces
     across train and dev. `split_by_identity()` partitions strictly by identity
     stem with stratified PrintAttack allocation and asserts zero overlap.
  2. Zero-unzip O(1) I/O: When `SynthASpoof.zip` is repacked as ZIP_STORED
     (12.37 GB, 103,797 PNGs), each PyTorch DataLoader worker opens a lazy
     read-only ZipFile handle and reads members directly without extracting
     100k+ files to `/tmp` or `/kaggle/working`.
  3. Species-aware labels & class balancing: Preserves exact attack species
     (`bonafide`, `replay_webcam`, `replay_samsung`, `replay_ipad`, `print`) for
     ISO/IEC 30107-3 worst-case APCER reporting, and provides a 50/50 live/spoof
     sampler balanced across attack species (preventing `PrintAttack`, 3.8k
     images, from being drowned out by 75k replay images).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import io
import json
import random
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

ATTACK_DIR_TO_SPECIES = {
    "bonafide": "bonafide",
    "webcam_replayattack": "replay_webcam",
    "samsung_replayattack": "replay_samsung",
    "ipad_replayattack": "replay_ipad",
    "printattack": "print",
}
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class SampleRecord:
    member: str
    label: int          # 0 = live (bona fide), 1 = spoof (attack)
    species: str        # bonafide | replay_webcam | replay_samsung | replay_ipad | print
    identity_id: str    # filename stem (e.g. "img238724")


def _is_junk_member(name: str) -> bool:
    if not name or name.endswith("/"):
        return True
    parts = name.split("/")
    base = parts[-1]
    return "__MACOSX" in parts or base.startswith("._") or base == ".DS_Store"


def parse_member_metadata(member: str) -> SampleRecord | None:
    """Parse (label, species, identity_id) from a SynthASpoof archive member path."""
    if _is_junk_member(member):
        return None
    p = Path(member)
    if p.suffix.lower() not in VALID_EXTS:
        return None
    parts_lower = [part.lower() for part in p.parts[:-1]]
    species = None
    for part in reversed(parts_lower):
        if part in ATTACK_DIR_TO_SPECIES:
            species = ATTACK_DIR_TO_SPECIES[part]
            break
    if species is None:
        return None
    label = 0 if species == "bonafide" else 1
    return SampleRecord(
        member=member,
        label=label,
        species=species,
        identity_id=p.stem,
    )


def find_synthaspoof_zip(search_roots: Sequence[str | Path] = ("/kaggle/input", ".")) -> Path:
    """Locate SynthASpoof.zip via glob (never hardcode Kaggle mount path)."""
    for root in search_roots:
        r = Path(root)
        if not r.exists():
            continue
        matches = sorted(glob.glob(str(r / "**" / "SynthASpoof.zip"), recursive=True))
        if matches:
            return Path(matches[0])
    raise FileNotFoundError(f"SynthASpoof.zip not found under {list(search_roots)}")


def index_synthaspoof_zip(zip_path: str | Path) -> tuple[list[SampleRecord], dict[str, Any]]:
    """Index all valid images inside SynthASpoof.zip without extracting anything."""
    zp = Path(zip_path)
    records: list[SampleRecord] = []
    skipped_junk = 0
    skipped_other = 0
    species_counts: Counter[str] = Counter()
    compressed_entries = 0

    with zipfile.ZipFile(zp, "r") as zf:
        for info in zf.infolist():
            if _is_junk_member(info.filename):
                skipped_junk += 1
                continue
            rec = parse_member_metadata(info.filename)
            if rec is None:
                skipped_other += 1
                continue
            if info.compress_type != zipfile.ZIP_STORED:
                compressed_entries += 1
            records.append(rec)
            species_counts[rec.species] += 1

    records.sort(key=lambda r: r.member)
    unique_ids = len({r.identity_id for r in records})
    meta = {
        "zip_path": str(zp),
        "zip_bytes": zp.stat().st_size,
        "n_records": len(records),
        "n_unique_identities": unique_ids,
        "species_counts": dict(sorted(species_counts.items())),
        "skipped_junk": skipped_junk,
        "skipped_other": skipped_other,
        "all_zip_stored": compressed_entries == 0,
        "compressed_entries": compressed_entries,
    }
    return records, meta


def split_by_identity(
    records: Sequence[SampleRecord],
    *,
    val_ratio: float = 0.15,
    seed: int = 2022,
) -> tuple[list[SampleRecord], list[SampleRecord]]:
    """Split records into (train, dev) with ZERO identity overlap and stratified species."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    id_to_records: dict[str, list[SampleRecord]] = defaultdict(list)
    id_to_species_sig: dict[str, tuple[str, ...]] = {}
    for rec in records:
        id_to_records[rec.identity_id].append(rec)
    for ident, recs in id_to_records.items():
        id_to_species_sig[ident] = tuple(sorted({r.species for r in recs}))

    # Stratify identities by which species they contain (ensures PrintAttack is balanced)
    sig_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for ident in sorted(id_to_records):
        sig_groups[id_to_species_sig[ident]].append(ident)

    rng = random.Random(seed)
    train_ids: set[str] = set()
    dev_ids: set[str] = set()

    for sig in sorted(sig_groups):
        ids = list(sig_groups[sig])
        rng.shuffle(ids)
        n_dev = int(round(len(ids) * val_ratio))
        if len(ids) >= 2:
            n_dev = max(1, min(len(ids) - 1, n_dev))
        else:
            n_dev = 0
        dev_ids.update(ids[:n_dev])
        train_ids.update(ids[n_dev:])

    assert train_ids.isdisjoint(dev_ids), "Identity leakage detected between train and dev!"
    train_recs = [r for r in records if r.identity_id in train_ids]
    dev_recs = [r for r in records if r.identity_id in dev_ids]
    return train_recs, dev_recs


def split_train_dev_test_by_identity(
    records: Sequence[SampleRecord],
    *,
    train_ratio: float = 0.70,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 2022,
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    """Split records into (train, dev, test) with ZERO identity overlap across all 3 splits.

    Stratifies identities by their species signature so minority classes (e.g. PrintAttack)
    appear proportionally in train, dev, and held-out test.
    """
    total_r = train_ratio + dev_ratio + test_ratio
    if not (0.999 <= total_r <= 1.001) or min(train_ratio, dev_ratio, test_ratio) <= 0.0:
        raise ValueError(f"Ratios must be positive and sum to 1.0, got {(train_ratio, dev_ratio, test_ratio)}")

    id_to_records: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        id_to_records[rec.identity_id].append(rec)

    sig_groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for ident in sorted(id_to_records):
        sig = tuple(sorted({r.species for r in id_to_records[ident]}))
        sig_groups[sig].append(ident)

    rng = random.Random(seed)
    train_ids: set[str] = set()
    dev_ids: set[str] = set()
    test_ids: set[str] = set()

    for sig in sorted(sig_groups):
        ids = list(sig_groups[sig])
        rng.shuffle(ids)
        n = len(ids)
        if n >= 3:
            n_dev = max(1, int(round(n * dev_ratio)))
            n_test = max(1, int(round(n * test_ratio)))
            while n_dev + n_test >= n:
                if n_dev >= n_test and n_dev > 1:
                    n_dev -= 1
                elif n_test > 1:
                    n_test -= 1
                else:
                    break
        elif n == 2:
            n_dev, n_test = 1, 0
        else:
            n_dev, n_test = 0, 0
        dev_ids.update(ids[:n_dev])
        test_ids.update(ids[n_dev : n_dev + n_test])
        train_ids.update(ids[n_dev + n_test :])

    assert train_ids.isdisjoint(dev_ids), "Identity leakage between train and dev!"
    assert train_ids.isdisjoint(test_ids), "Identity leakage between train and test!"
    assert dev_ids.isdisjoint(test_ids), "Identity leakage between dev and test!"
    train_recs = [r for r in records if r.identity_id in train_ids]
    dev_recs = [r for r in records if r.identity_id in dev_ids]
    test_recs = [r for r in records if r.identity_id in test_ids]
    return train_recs, dev_recs, test_recs


def compute_species_balanced_weights(records: Sequence[SampleRecord]) -> np.ndarray:
    """Per-sample sampling weights: 50% live, 50% spoof split evenly across spoof species."""
    counts = Counter(r.species for r in records)
    spoof_species = sorted(sp for sp in counts if sp != "bonafide")
    if "bonafide" not in counts or not spoof_species:
        return np.ones(len(records), dtype=np.float64)

    live_weight = 0.5 / counts["bonafide"]
    spoof_species_share = 0.5 / len(spoof_species)
    weights = np.empty(len(records), dtype=np.float64)
    for i, rec in enumerate(records):
        if rec.label == 0:
            weights[i] = live_weight
        else:
            weights[i] = spoof_species_share / counts[rec.species]
    return weights


def _decode_rgb_bytes(raw: bytes) -> np.ndarray:
    """Fast RGB uint8 HxWx3 decoding (prefers OpenCV imdecode, falls back to PIL)."""
    try:
        import cv2

        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        pass
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def crop_face_square(
    rgb: np.ndarray,
    box: Sequence[float],
    *,
    scale: float = 1.3,
) -> np.ndarray:
    """Enlarge face bounding box [x1, y1, x2, y2] into a square scaled by `scale`.

    Matches `seminar2/data/prepare_ocim.py` and Cao & Ma (WACV 2025) supplementary
    (scale=1.3 around the face center). Set scale=1.0 for tight box ablation.
    """
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if scale <= 1.0:
        a = int(max(0, round(x1)))
        b = int(max(0, round(y1)))
        c = int(min(w, round(x2)))
        d = int(min(h, round(y2)))
    else:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        half = 0.5 * max(x2 - x1, y2 - y1) * float(scale)
        a = int(max(0, cx - half))
        b = int(max(0, cy - half))
        c = int(min(w, cx + half))
        d = int(min(h, cy + half))
    if c <= a or d <= b:
        return rgb
    return rgb[b:d, a:c]


def load_face_boxes(boxes_path: str | Path) -> dict[str, list[float] | None]:
    """Load precomputed MTCNN face boxes ({member: [x1,y1,x2,y2] or None}) from .json/.json.gz/.jsonl."""
    p = Path(boxes_path)
    if p.suffix == ".gz":
        raw = gzip.open(p, "rt", encoding="utf-8").read()
        data = json.loads(raw)
        return data.get("boxes", data) if isinstance(data, dict) else {}
    if p.suffix == ".jsonl":
        out: dict[str, list[float] | None] = {}
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                out[row["member"]] = row.get("box")
        return out
    data = json.loads(p.read_text(encoding="utf-8"))
    return data.get("boxes", data) if isinstance(data, dict) else {}


class SynthASpoofZipDataset:
    """Lazy multi-worker PyTorch-compatible Dataset reading straight from SynthASpoof.zip."""

    def __init__(
        self,
        zip_path: str | Path,
        records: Sequence[SampleRecord],
        *,
        image_size: int = 256,
        transform: Callable[[np.ndarray], Any] | None = None,
        return_metadata: bool = False,
        normalize_minus_one_to_one: bool = True,
        face_boxes: dict[str, list[float] | None] | None = None,
        boxes_path: str | Path | None = None,
        crop_scale: float = 1.3,
        drop_missing_faces: bool = True,
    ) -> None:
        self.zip_path = str(Path(zip_path))
        self.image_size = int(image_size)
        self.transform = transform
        self.return_metadata = return_metadata
        self.normalize_minus_one_to_one = normalize_minus_one_to_one
        self.crop_scale = float(crop_scale)
        self._zf: zipfile.ZipFile | None = None

        boxes = face_boxes if face_boxes is not None else (load_face_boxes(boxes_path) if boxes_path else None)
        self.face_boxes = boxes
        if boxes is not None and drop_missing_faces:
            self.records = [r for r in records if boxes.get(r.member) is not None]
        else:
            self.records = list(records)

    def _get_zf(self) -> zipfile.ZipFile:
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path, "r")
        return self._zf

    def __getstate__(self) -> dict[str, Any]:
        # Never pickle open file handles across DataLoader worker processes
        state = self.__dict__.copy()
        state["_zf"] = None
        return state

    def __len__(self) -> int:
        return len(self.records)

    def _default_to_tensor(self, rgb: np.ndarray) -> Any:
        import torch

        if rgb.shape[0] != self.image_size or rgb.shape[1] != self.image_size:
            try:
                import cv2

                rgb = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
            except ImportError:
                from PIL import Image

                rgb = np.asarray(
                    Image.fromarray(rgb).resize((self.image_size, self.image_size), Image.BILINEAR),
                    dtype=np.uint8,
                )
        t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        if self.normalize_minus_one_to_one:
            # Matches UniDefense/FSL normalization to [-1, 1]
            t = (t - 0.5) / 0.5
        return t

    def __getitem__(self, idx: int) -> Any:
        rec = self.records[idx]
        raw = self._get_zf().read(rec.member)
        rgb = _decode_rgb_bytes(raw)
        if self.face_boxes is not None:
            box = self.face_boxes.get(rec.member)
            if box is not None:
                rgb = crop_face_square(rgb, box, scale=self.crop_scale)
        img = self.transform(rgb) if self.transform is not None else self._default_to_tensor(rgb)
        if self.return_metadata:
            return img, rec.label, rec.species, rec.identity_id
        return img, rec.label

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None


def inspect_archive(
    zip_path: Path,
    *,
    sample_n: int = 100,
    val_ratio: float = 0.15,
    seed: int = 2022,
    bench_workers: int = 2,
    bench_batches: int = 8,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run full data integrity + resolution + DataLoader speed preflight on SynthASpoof.zip."""
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    t0 = time.perf_counter()
    records, meta = index_synthaspoof_zip(zip_path)
    index_s = round(time.perf_counter() - t0, 3)

    train_recs, dev_recs = split_by_identity(records, val_ratio=val_ratio, seed=seed)
    train_ids = {r.identity_id for r in train_recs}
    dev_ids = {r.identity_id for r in dev_recs}
    overlap = len(train_ids & dev_ids)
    assert overlap == 0, f"Identity overlap={overlap}"

    rng = random.Random(seed)
    sample_recs = rng.sample(records, min(sample_n, len(records)))
    shapes: Counter[tuple[int, ...]] = Counter()
    corrupt: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for rec in sample_recs:
            try:
                rgb = _decode_rgb_bytes(zf.read(rec.member))
                shapes[tuple(rgb.shape)] += 1
            except Exception as exc:
                corrupt.append(f"{rec.member}: {exc}")

    # Benchmark multi-worker balanced DataLoader throughput
    ds = SynthASpoofZipDataset(zip_path, train_recs, image_size=256, return_metadata=True)
    weights = compute_species_balanced_weights(train_recs)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=min(len(train_recs), batch_size * bench_batches),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=bench_workers)
    t_load = time.perf_counter()
    seen_images = 0
    batch_species: Counter[str] = Counter()
    last_shape: list[int] = []
    for imgs, labels, species, _ids in loader:
        seen_images += int(imgs.shape[0])
        last_shape = list(imgs.shape)
        batch_species.update(species)
    load_s = max(time.perf_counter() - t_load, 1e-6)
    ds.close()

    return {
        "meta": meta,
        "index_seconds": index_s,
        "split": {
            "val_ratio": val_ratio,
            "seed": seed,
            "train_images": len(train_recs),
            "dev_images": len(dev_recs),
            "train_identities": len(train_ids),
            "dev_identities": len(dev_ids),
            "identity_overlap": overlap,
            "train_species": dict(sorted(Counter(r.species for r in train_recs).items())),
            "dev_species": dict(sorted(Counter(r.species for r in dev_recs).items())),
        },
        "sample_decode": {
            "checked": len(sample_recs),
            "corrupt_count": len(corrupt),
            "corrupt_examples": corrupt[:5],
            "shapes": {str(k): v for k, v in shapes.most_common(10)},
        },
        "dataloader_bench": {
            "num_workers": bench_workers,
            "batch_size": batch_size,
            "seen_images": seen_images,
            "seconds": round(load_s, 3),
            "images_per_sec": round(seen_images / load_s, 1),
            "tensor_shape": last_shape,
            "sampled_species": dict(sorted(batch_species.items())),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect and benchmark SynthASpoof.zip loader.")
    ap.add_argument("--zip", type=Path, help="Path to SynthASpoof.zip (auto-discovered if omitted)")
    ap.add_argument("--sample-n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args(argv)

    zp = args.zip if args.zip else find_synthaspoof_zip()
    report = inspect_archive(
        zp,
        sample_n=args.sample_n,
        bench_workers=args.workers,
        bench_batches=args.batches,
        batch_size=args.batch_size,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
