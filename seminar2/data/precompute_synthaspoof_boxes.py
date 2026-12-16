"""One-time MTCNN face-box precomputation for SynthASpoof.zip (zero-unzip, batched GPU).

Why store bounding boxes instead of duplicating 12 GB of cropped PNGs:
  - Both SynthASpoof's official README (`crop_face.py`) and Cao & Ma (WACV 2025)
    supplementary require MTCNN face detection & cropping before training.
  - Precomputing the largest MTCNN face box `[x1, y1, x2, y2]` for all 103,797
    images once into a compact `synthaspoof_mtcnn_boxes.json.gz` (~4-5 MB)
    avoids duplicating 12 GB of images and lets `SynthASpoofZipDataset` apply
    the exact 1.3x enlarged square crop (or 1.0x ablation) on the fly in RAM.
  - Also records exact Failure-to-Acquire (FTA / no-face) rates overall and
    per attack species for ISO/IEC 19795-1 compliance.

Usage (Kaggle GPU / local GPU):
  python seminar2/data/precompute_synthaspoof_boxes.py \
      --zip /kaggle/input/notebooks/chinguyeen/bio-data-synthaspoof-fetch/SynthASpoof.zip \
      --out synthaspoof_mtcnn_boxes.json.gz \
      --device auto --batch-size 64 --min-face-size 40
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.data.synthaspoof import _decode_rgb_bytes, find_synthaspoof_zip, index_synthaspoof_zip


def select_largest_box(boxes, probs=None, *, min_prob: float = 0.9) -> list[float] | None:
    if boxes is None or len(boxes) == 0:
        return None
    candidates = []
    for idx, b in enumerate(boxes):
        if probs is not None:
            p = probs[idx]
            if p is None or float(p) < min_prob:
                continue
        candidates.append(b)
    if not candidates:
        return None
    best = max(candidates, key=lambda b: max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1])))
    return [round(float(v), 2) for v in best[:4]]


def _detect_batch(mtcnn: Any, pil_images: list[Image.Image], *, min_prob: float = 0.9) -> list[list[float] | None]:
    """Run batched MTCNN detection when all images share the same size; safe per-image fallback."""
    if not pil_images:
        return []
    sizes = {im.size for im in pil_images}
    if len(pil_images) > 1 and len(sizes) == 1:
        try:
            batch_boxes, batch_probs = mtcnn.detect(pil_images)
            return [select_largest_box(b, p, min_prob=min_prob) for b, p in zip(batch_boxes, batch_probs)]
        except Exception:
            pass
    out: list[list[float] | None] = []
    for im in pil_images:
        det_boxes, probs = mtcnn.detect(im)
        out.append(select_largest_box(det_boxes, probs, min_prob=min_prob))
    return out


def summarize_fta_by_species(
    records: Sequence[Any],
    boxes: dict[str, list[float] | None],
) -> dict[str, dict[str, Any]]:
    """Compute ISO/IEC 19795-1 Failure-to-Acquire (FTA) breakdown per attack species."""
    totals: Counter[str] = Counter()
    misses: Counter[str] = Counter()
    for rec in records:
        if rec.member not in boxes:
            continue
        totals[rec.species] += 1
        if boxes[rec.member] is None:
            misses[rec.species] += 1
    out: dict[str, dict[str, Any]] = {}
    for sp in sorted(totals):
        n = totals[sp]
        m = misses[sp]
        out[sp] = {
            "total": int(n),
            "detected": int(n - m),
            "no_face": int(m),
            "fta_pct": round(100.0 * m / max(1, n), 3),
        }
    return out


def precompute_boxes(
    zip_path: Path,
    out_path: Path,
    *,
    device: str = "auto",
    min_face_size: int = 40,
    min_prob: float = 0.9,
    batch_size: int = 64,
    limit: int | None = None,
    checkpoint_every: int = 10000,
    detector: Any | None = None,
) -> dict[str, Any]:
    if detector is None:
        import torch
        from facenet_pytorch import MTCNN

        dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        mtcnn = MTCNN(keep_all=True, min_face_size=min_face_size, device=dev)
    else:
        dev = device
        mtcnn = detector

    records, _meta = index_synthaspoof_zip(zip_path)
    if limit is not None:
        records = records[:limit]

    boxes: dict[str, list[float] | None] = {}
    if out_path.exists():
        try:
            prev = json.loads(
                gzip.open(out_path, "rt", encoding="utf-8").read()
                if out_path.suffix == ".gz"
                else out_path.read_text(encoding="utf-8")
            )
            boxes.update(prev.get("boxes", {}))
            print(f"[resume] Loaded {len(boxes)} existing boxes from {out_path}", flush=True)
        except Exception as exc:
            print(f"[warn] Could not resume from {out_path}: {exc}", flush=True)

    t0 = time.perf_counter()
    detected = sum(1 for v in boxes.values() if v is not None)
    missing = sum(1 for v in boxes.values() if v is None)
    processed_now = 0
    next_ckpt = checkpoint_every

    def _save() -> None:
        fta_by_species = summarize_fta_by_species(records, boxes)
        payload = {
            "source_zip": zip_path.name,
            "detector": f"facenet_pytorch.MTCNN(keep_all=True, min_face_size={min_face_size}, min_prob={min_prob})",
            "min_prob": float(min_prob),
            "total_records": len(records),
            "computed": len(boxes),
            "detected": detected,
            "no_face": missing,
            "fta_pct": round(100.0 * missing / max(1, len(boxes)), 3),
            "fta_by_species": fta_by_species,
            "boxes": boxes,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        txt = json.dumps(payload, separators=(",", ":"))
        if out_path.suffix == ".gz":
            with gzip.open(out_path, "wt", encoding="utf-8") as fh:
                fh.write(txt)
        else:
            out_path.write_text(txt, encoding="utf-8")

    pending = [rec for rec in records if rec.member not in boxes]
    bs = max(1, int(batch_size))

    with zipfile.ZipFile(zip_path, "r") as zf:
        for start in range(0, len(pending), bs):
            chunk = pending[start : start + bs]
            pil_batch = [Image.fromarray(_decode_rgb_bytes(zf.read(r.member))) for r in chunk]
            chunk_boxes = _detect_batch(mtcnn, pil_batch, min_prob=min_prob)
            for rec, box in zip(chunk, chunk_boxes):
                boxes[rec.member] = box
                processed_now += 1
                if box is not None:
                    detected += 1
                else:
                    missing += 1
            if processed_now >= next_ckpt:
                _save()
                elapsed = max(time.perf_counter() - t0, 1e-6)
                rate = processed_now / elapsed
                print(
                    f"[progress] {len(boxes)}/{len(records)} "
                    f"detected={detected} no_face={missing} "
                    f"fta={100.0 * missing / max(1, len(boxes)):.2f}% ({rate:.1f} img/s)",
                    flush=True,
                )
                next_ckpt += checkpoint_every

    _save()
    elapsed = round(time.perf_counter() - t0, 2)
    fta_by_species = summarize_fta_by_species(records, boxes)
    summary = {
        "device": dev,
        "batch_size": bs,
        "min_prob": float(min_prob),
        "total_records": len(records),
        "detected": detected,
        "no_face": missing,
        "detect_rate_pct": round(100.0 * detected / max(1, len(records)), 3),
        "fta_pct": round(100.0 * missing / max(1, len(records)), 3),
        "fta_by_species": fta_by_species,
        "out_path": str(out_path),
        "out_bytes": out_path.stat().st_size,
        "elapsed_seconds": elapsed,
    }
    print("PRECOMPUTE SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Precompute MTCNN face boxes for SynthASpoof.zip.")
    ap.add_argument("--zip", type=Path, help="Path to SynthASpoof.zip (auto-discovered if omitted)")
    ap.add_argument("--out", type=Path, default=Path("synthaspoof_mtcnn_boxes.json.gz"))
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--min-face-size", type=int, default=40)
    ap.add_argument("--min-prob", type=float, default=0.9)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="Optional cap for quick smoke test")
    ap.add_argument("--checkpoint-every", type=int, default=10000)
    args = ap.parse_args(argv)

    zp = args.zip if args.zip else find_synthaspoof_zip()
    precompute_boxes(
        zp,
        args.out,
        device=args.device,
        min_face_size=args.min_face_size,
        min_prob=args.min_prob,
        batch_size=args.batch_size,
        limit=args.limit,
        checkpoint_every=args.checkpoint_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
