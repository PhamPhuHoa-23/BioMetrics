"""One-time MTCNN face-box precomputation for SynthASpoof.zip (zero-unzip).

Why store bounding boxes instead of duplicating 12 GB of cropped PNGs:
  - Both SynthASpoof's official README (`crop_face.py`) and Cao & Ma (WACV 2025)
    supplementary require MTCNN face detection & cropping before training.
  - Precomputing the largest MTCNN face box `[x1, y1, x2, y2]` for all 103,797
    images once into a compact `synthaspoof_mtcnn_boxes.json.gz` (~4-5 MB)
    avoids duplicating 12 GB of images and lets `SynthASpoofZipDataset` apply
    the exact 1.3x enlarged square crop (or 1.0x ablation) on the fly in RAM.

Usage (Kaggle GPU / local GPU):
  python seminar2/data/precompute_synthaspoof_boxes.py \
      --zip /kaggle/input/notebooks/chinguyeen/bio-data-synthaspoof-fetch/SynthASpoof.zip \
      --out synthaspoof_mtcnn_boxes.json.gz \
      --device auto --min-face-size 64
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Sequence

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.data.synthaspoof import _decode_rgb_bytes, find_synthaspoof_zip, index_synthaspoof_zip


def select_largest_box(boxes) -> list[float] | None:
    if boxes is None or len(boxes) == 0:
        return None
    best = max(boxes, key=lambda b: max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1])))
    return [round(float(v), 2) for v in best[:4]]


def precompute_boxes(
    zip_path: Path,
    out_path: Path,
    *,
    device: str = "auto",
    min_face_size: int = 64,
    limit: int | None = None,
    checkpoint_every: int = 5000,
) -> dict:
    import torch
    from facenet_pytorch import MTCNN

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    mtcnn = MTCNN(keep_all=True, min_face_size=min_face_size, device=dev)

    records, meta = index_synthaspoof_zip(zip_path)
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

    def _save() -> None:
        payload = {
            "source_zip": zip_path.name,
            "detector": f"facenet_pytorch.MTCNN(keep_all=True, min_face_size={min_face_size})",
            "total_records": len(records),
            "computed": len(boxes),
            "detected": detected,
            "no_face": missing,
            "boxes": boxes,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        txt = json.dumps(payload, separators=(",", ":"))
        if out_path.suffix == ".gz":
            with gzip.open(out_path, "wt", encoding="utf-8") as fh:
                fh.write(txt)
        else:
            out_path.write_text(txt, encoding="utf-8")

    with zipfile.ZipFile(zip_path, "r") as zf:
        for idx, rec in enumerate(records, 1):
            if rec.member in boxes:
                continue
            rgb = _decode_rgb_bytes(zf.read(rec.member))
            det_boxes, _probs = mtcnn.detect(Image.fromarray(rgb))
            box = select_largest_box(det_boxes)
            boxes[rec.member] = box
            processed_now += 1
            if box is not None:
                detected += 1
            else:
                missing += 1
            if processed_now % checkpoint_every == 0:
                _save()
                elapsed = max(time.perf_counter() - t0, 1e-6)
                rate = processed_now / elapsed
                print(
                    f"[progress] {idx}/{len(records)} computed={len(boxes)} "
                    f"detected={detected} no_face={missing} ({rate:.1f} img/s)",
                    flush=True,
                )

    _save()
    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "device": dev,
        "total_records": len(records),
        "detected": detected,
        "no_face": missing,
        "detect_rate_pct": round(100.0 * detected / max(1, len(records)), 2),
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
    ap.add_argument("--min-face-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="Optional cap for quick smoke test")
    ap.add_argument("--checkpoint-every", type=int, default=5000)
    args = ap.parse_args(argv)

    zp = args.zip if args.zip else find_synthaspoof_zip()
    precompute_boxes(
        zp,
        args.out,
        device=args.device,
        min_face_size=args.min_face_size,
        limit=args.limit,
        checkpoint_every=args.checkpoint_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
