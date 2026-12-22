"""Face verification (1:1) and identification (1:N) behind the PAD gate, for the LiveCheck demo.

Pipeline (one probe image):
  1. face detection + 1.3x crop (infer.crop_with_face_box, MTCNN or Haar fallback)
  2. PAD score from the FSL model (spoof probability). If the PAD stage says "attack",
     the request is rejected here and no face comparison is made.
  3. embedding: facenet-pytorch InceptionResnetV1(pretrained="vggface2"), 512-d, L2-normalised
  4. comparison: cosine similarity against the enrolled template(s); accept if >= threshold

Template: one 512-d float32 vector per enrolled identity (mean of the L2-normalised
enrollment embeddings, re-normalised), i.e. 512 * 4 = 2048 bytes. A 1:N search is one
(N x 512) @ (512,) matrix-vector product, so its cost grows linearly with N.

Default decision threshold: cosine similarity >= 0.70.
  Source: DeepFace (serengil/deepface, file deepface/config/threshold.py) lists, for its
  "Facenet512" model (Inception-ResNet-v1 of davidsandberg/facenet, 512-d), a cosine
  DISTANCE threshold of 0.30, i.e. a cosine SIMILARITY of 1 - 0.30 = 0.70. The same file
  lists euclidean_l2 = 1.04 for that model, which corresponds to cosine similarity
  1 - 1.04^2 / 2 = 0.459; the two values disagree, which shows they are heuristics.
  facenet-pytorch itself (README) recommends no threshold; its "vggface2" weights are the
  davidsandberg 20180402-114759 checkpoint (LFW accuracy 0.9965 as listed there).
  The threshold was NOT tuned on any of our test data (we have no face-verification test
  set in this project). It is configurable (--match-threshold, or the `match_threshold`
  form field of each request). Treat any accept/reject at the margin as uncalibrated.

Privacy: the gallery lives in memory. With --persist-gallery it is also written to
seminar2/results/.demo_gallery/ (a `.gitignore` containing `*` is created there first, so
nothing in that folder can be committed). Only templates and names are stored, never images.

CLI (cost of 1:N matching with random unit templates, no faces needed):
  python seminar2/demo/verify.py --bench 10 100 1000 10000 100000
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

EMB_DIM = 512
DEFAULT_MATCH_THRESHOLD = 0.70
THRESHOLD_SOURCE = (
    "1 - cosine distance 0.30 of DeepFace 'Facenet512' (deepface/config/threshold.py); "
    "not tuned on our data"
)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GALLERY_DIR = REPO_ROOT / "seminar2" / "results" / ".demo_gallery"
_NAME_RE = re.compile(r"^[\w .\-]{1,40}$", re.UNICODE)


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def clean_name(name: str) -> str:
    name = (name or "").strip()
    if not _NAME_RE.match(name):
        raise ValueError("name must be 1-40 letters, digits, spaces, '.', '-' or '_'")
    return name


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------


class FacenetEmbedder:
    """facenet-pytorch InceptionResnetV1 (VGGFace2 weights). Input: BGR face crop (uint8)."""

    name = "InceptionResnetV1 (facenet-pytorch, vggface2)"

    def __init__(self, device: str = "cpu") -> None:
        import torch
        from facenet_pytorch import InceptionResnetV1  # raises ImportError when missing

        self._torch = torch
        self.device = device
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    def embed(self, face_bgr: np.ndarray) -> np.ndarray:
        import cv2

        rgb = cv2.cvtColor(cv2.resize(face_bgr, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        # facenet_pytorch.fixed_image_standardization: (x - 127.5) / 128
        x = (rgb.astype(np.float32) - 127.5) / 128.0
        t = self._torch.from_numpy(x).permute(2, 0, 1)[None].to(self.device)
        with self._torch.no_grad():
            e = self.net(t)[0].cpu().numpy()
        return l2_normalize(e)


def try_load_embedder(device: str = "cpu") -> tuple[Any | None, str]:
    """Return (embedder, status). Never raises: a missing package or weights disables verification."""
    try:
        emb = FacenetEmbedder(device=device)
        return emb, "ok"
    except ImportError:
        return None, "facenet-pytorch is not installed (pip install --no-deps facenet-pytorch)"
    except Exception as exc:  # weight download failure, offline machine, ...
        return None, f"cannot load InceptionResnetV1 vggface2 weights: {type(exc).__name__}: {exc}"


class LazyEmbedder:
    """Loads the real embedder on first use (first call may download ~107 MB of weights)."""

    def __init__(self, loader: Callable[[], tuple[Any | None, str]]) -> None:
        self._loader = loader
        self._lock = threading.Lock()
        self._loaded = False
        self.embedder: Any | None = None
        self.status = "not loaded yet"

    @property
    def loaded(self) -> bool:
        return self._loaded

    def get(self) -> tuple[Any | None, str]:
        with self._lock:
            if not self._loaded:
                self.embedder, self.status = self._loader()
                self._loaded = True
        return self.embedder, self.status


def face_for_embedding(img_bgr: np.ndarray, tight_box: tuple[int, int, int, int] | None, margin: float = 0.10) -> np.ndarray:
    """Tight face box plus a small margin (the PAD model uses a looser 1.3x crop)."""
    if tight_box is None:
        return img_bgr
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = tight_box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    a, b = max(0, x1 - mx), max(0, y1 - my)
    c, d = min(w, x2 + mx), min(h, y2 + my)
    if c - a < 8 or d - b < 8:
        return img_bgr
    return img_bgr[b:d, a:c]


# ---------------------------------------------------------------------------
# Gallery
# ---------------------------------------------------------------------------


class Gallery:
    """In-memory template store; optional persistence to a self-gitignored folder."""

    def __init__(self, persist_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._sums: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}
        self.persist_dir = Path(persist_dir) if persist_dir else None
        if self.persist_dir is not None:
            self._load()

    # --- persistence -------------------------------------------------------
    def _ensure_dir(self) -> None:
        assert self.persist_dir is not None
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        gi = self.persist_dir / ".gitignore"
        if not gi.exists():
            gi.write_text("# biometric templates: never commit\n*\n", encoding="utf-8")

    def _file(self) -> Path:
        assert self.persist_dir is not None
        return self.persist_dir / "gallery.json"

    def _load(self) -> None:
        f = self._file()
        if not f.is_file():
            return
        data = json.loads(f.read_text(encoding="utf-8"))
        for name, rec in data.get("entries", {}).items():
            self._sums[name] = np.asarray(rec["sum"], dtype=np.float32)
            self._counts[name] = int(rec["count"])

    def _save(self) -> None:
        if self.persist_dir is None:
            return
        self._ensure_dir()
        data = {
            "embedding": "512-d L2-normalised, sum of enrollment embeddings",
            "entries": {n: {"sum": self._sums[n].tolist(), "count": self._counts[n]} for n in self._sums},
        }
        tmp = self._file().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, self._file())  # a crash while writing leaves the previous gallery intact

    def append_log(self, row: dict[str, Any]) -> None:
        if self.persist_dir is None:
            return
        self._ensure_dir()
        with (self.persist_dir / "match_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # --- API -----------------------------------------------------------------
    def enroll(self, name: str, emb: np.ndarray) -> dict[str, Any]:
        name = clean_name(name)
        e = l2_normalize(emb).reshape(-1)
        if e.shape != (EMB_DIM,) or not np.all(np.isfinite(e)) or not np.any(e):
            raise ValueError(f"embedding must be {EMB_DIM} finite values, not all zero")
        with self._lock:
            self._sums[name] = self._sums.get(name, np.zeros_like(e)) + e
            self._counts[name] = self._counts.get(name, 0) + 1
            self._save()
            n = self._counts[name]
        return {"name": name, "n_samples": n, "template_bytes": self.template_bytes()}

    def remove(self, name: str) -> bool:
        name = (name or "").strip()
        with self._lock:
            ok = self._sums.pop(name, None) is not None
            self._counts.pop(name, None)
            self._save()
        return ok

    def clear(self) -> None:
        with self._lock:
            self._sums.clear()
            self._counts.clear()
            self._save()

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._sums)

    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{"name": n, "n_samples": self._counts[n]} for n in sorted(self._sums)]

    def template(self, name: str) -> np.ndarray | None:
        name = (name or "").strip()  # enroll strips too
        with self._lock:
            s = self._sums.get(name)
            return None if s is None else l2_normalize(s)

    def matrix(self) -> tuple[list[str], np.ndarray]:
        with self._lock:
            names = sorted(self._sums)
            if not names:
                return [], np.zeros((0, EMB_DIM), dtype=np.float32)
            return names, l2_normalize(np.stack([self._sums[n] for n in names]))

    @staticmethod
    def template_bytes() -> int:
        return EMB_DIM * np.dtype(np.float32).itemsize

    def __len__(self) -> int:
        with self._lock:
            return len(self._sums)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def verify_1to1(probe: np.ndarray, template: np.ndarray, threshold: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    cos = float(np.dot(l2_normalize(probe).reshape(-1), template.reshape(-1)))
    match_us = (time.perf_counter() - t0) * 1e6
    return {
        "cosine": round(cos, 4),
        "match_threshold": float(threshold),
        "accept": bool(cos >= threshold),
        "match_us": round(match_us, 2),
        "comparisons": 1,
    }


def identify_1toN(
    probe: np.ndarray,
    names: list[str],
    mat: np.ndarray,
    threshold: float,
    top_k: int = 5,
) -> dict[str, Any]:
    """Open-set identification: best match if its cosine >= threshold, else 'unknown'."""
    n = len(names)
    if n == 0:
        return {"identity": None, "accept": False, "candidates": [], "comparisons": 0, "match_us": 0.0, "us_per_comparison": 0.0}
    q = l2_normalize(probe).reshape(-1)
    t0 = time.perf_counter()
    sims = mat @ q
    order = np.argsort(-sims)[: max(1, top_k)]
    match_us = (time.perf_counter() - t0) * 1e6
    best = int(order[0])
    accept = bool(sims[best] >= threshold)
    return {
        "identity": names[best] if accept else None,
        "accept": accept,
        "match_threshold": float(threshold),
        "candidates": [{"name": names[i], "cosine": round(float(sims[i]), 4)} for i in order],
        "comparisons": n,
        "match_us": round(match_us, 2),
        "us_per_comparison": round(match_us / n, 4),
    }


def benchmark_1toN(sizes: list[int], repeats: int = 20, seed: int = 0) -> list[dict[str, Any]]:
    """Time 1:N search over N random unit templates (numpy, float32, this machine's CPU)."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        mat = l2_normalize(rng.standard_normal((n, EMB_DIM)).astype(np.float32))
        q = l2_normalize(rng.standard_normal(EMB_DIM).astype(np.float32))
        names = [str(i) for i in range(n)]
        identify_1toN(q, names, mat, DEFAULT_MATCH_THRESHOLD)  # warm-up
        times = []
        for _ in range(repeats):
            times.append(identify_1toN(q, names, mat, DEFAULT_MATCH_THRESHOLD)["match_us"])
        med = float(np.median(times))
        rows.append(
            {
                "n_templates": n,
                "gallery_bytes": n * Gallery.template_bytes(),
                "median_search_us": round(med, 2),
                "us_per_comparison": round(med / n, 4),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="1:N matching cost of 512-d float32 templates (random vectors).")
    ap.add_argument("--bench", type=int, nargs="+", default=[10, 100, 1000, 10000, 100000])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args(argv)
    rows = benchmark_1toN(a.bench, repeats=a.repeats)
    print(f"template = {EMB_DIM} x float32 = {Gallery.template_bytes()} bytes")
    print(f"{'N':>8} {'gallery':>12} {'search (us)':>12} {'us/comparison':>14}")
    for r in rows:
        print(f"{r['n_templates']:>8} {r['gallery_bytes']:>12} {r['median_search_us']:>12.1f} {r['us_per_comparison']:>14.4f}")
    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
