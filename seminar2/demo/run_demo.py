"""One-command setup check and launcher for the LiveCheck web demo.

Downloads the default NUAA FSL checkpoint from GitHub Release (into a gitignored
cache under seminar2/results/.demo_cache/), verifies its SHA-256 digest, runs a
startup warmup pass, and serves LiveCheck on http://127.0.0.1:8000.

Usage:
  python seminar2/demo/run_demo.py                 # download if needed + launch server
  python seminar2/demo/run_demo.py --check         # self-test model + API and exit
  python seminar2/demo/run_demo.py --device cpu    # force CPU (predictable ~40 ms/image)
  python seminar2/demo/run_demo.py --match-threshold 0.7 --persist-gallery   # enroll/verify options
  python seminar2/demo/run_demo.py --no-verify      # PAD only (no face verification stage)
"""
import argparse
import hashlib
import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RELEASE_REPO = "PhamPhuHoa-23/BioMetrics"
DEFAULT_RELEASE_TAG = "checkpoints-nuaa-20261113"
DEFAULT_CKPT_NAME = "v1_fsl_best_s2022.bin"
DEFAULT_CKPT_SHA256 = "942e7b1b53881f4ada7b3a62dc6e9d0c87500219cfde077aea9f0965530691e2"
DEFAULT_CACHE_DIR = ROOT / "seminar2" / "results" / ".demo_cache"

REQUIRED_PKGS = [
    ("torch", "torch>=2.0"),
    ("torchvision", "torchvision"),
    ("timm", "timm==0.9.16"),
    ("cv2", "opencv-python-headless"),
    ("numpy", "numpy"),
    ("fastapi", "fastapi>=0.110"),
    ("uvicorn", "uvicorn>=0.29"),
    ("multipart", "python-multipart"),
]


def check_environment():
    missing = [pkg for mod, pkg in REQUIRED_PKGS if importlib.util.find_spec(mod) is None]
    if missing:
        sys.exit(
            "Missing required packages: " + ", ".join(missing) + "\n"
            "Install with:\n"
            "  pip install -r seminar2/demo/web/requirements.txt\n"
            "  pip install --no-deps facenet-pytorch"
        )
    if importlib.util.find_spec("facenet_pytorch") is None:
        print(
            "[warn] facenet-pytorch is not installed: falling back to OpenCV Haar "
            "(install `pip install --no-deps facenet-pytorch` for MTCNN). "
            "The enroll/verify/identify stage is disabled without it.",
            file=sys.stderr,
        )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_checkpoint(ckpt_arg: str | None) -> Path:
    if ckpt_arg:
        p = Path(ckpt_arg)
        if not p.is_file():
            sys.exit(f"Checkpoint not found: {p}")
        return p

    target = DEFAULT_CACHE_DIR / DEFAULT_CKPT_NAME
    if target.is_file():
        digest = sha256_file(target)
        if digest == DEFAULT_CKPT_SHA256:
            return target
        print(f"[warn] Cached checkpoint SHA-256 mismatch ({digest[:12]}), re-downloading...", file=sys.stderr)

    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gh = shutil.which("gh")
    if not gh:
        sys.exit(
            f"Checkpoint {DEFAULT_CKPT_NAME} not found at {target}, and `gh` CLI is not installed.\n"
            f"Download {DEFAULT_CKPT_NAME} from GitHub Release {DEFAULT_RELEASE_TAG} "
            f"(https://github.com/{DEFAULT_RELEASE_REPO}/releases/tag/{DEFAULT_RELEASE_TAG})\n"
            f"and pass `--ckpt <path>`."
        )

    print(f"Downloading {DEFAULT_CKPT_NAME} from release {DEFAULT_RELEASE_TAG}...", flush=True)
    subprocess.run(
        [
            gh, "release", "download", DEFAULT_RELEASE_TAG,
            "-R", DEFAULT_RELEASE_REPO,
            "-p", DEFAULT_CKPT_NAME,
            "-D", str(DEFAULT_CACHE_DIR),
            "--clobber",
        ],
        check=True,
    )
    digest = sha256_file(target)
    if digest != DEFAULT_CKPT_SHA256:
        target.unlink(missing_ok=True)
        sys.exit(f"Downloaded checkpoint failed SHA-256 check: expected {DEFAULT_CKPT_SHA256}, got {digest}")
    return target


def ensure_submodule() -> Path:
    repo = ROOT / "docs" / "UniDefense"
    if not (repo / "model" / "fsl.py").is_file():
        sys.exit(
            f"Submodule docs/UniDefense is missing ({repo / 'model' / 'fsl.py'} not found).\n"
            "Run: git submodule update --init --recursive"
        )
    return repo


def run_self_check(app, dev: str):
    import cv2
    import numpy as np
    from fastapi.testclient import TestClient

    client = TestClient(app)
    r_root = client.get("/")
    r_info = client.get("/api/info")
    assert r_root.status_code == 200, f"GET / returned {r_root.status_code}"
    assert r_info.status_code == 200, f"GET /api/info returned {r_info.status_code}"
    info = r_info.json()

    dummy = np.full((256, 256, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", dummy)
    assert ok
    t0 = time.perf_counter()
    r_pred = client.post(
        "/api/predict",
        files={"image": ("smoke.jpg", buf.tobytes(), "image/jpeg")},
        data={"threshold": str(info["default_threshold"]), "cropped": "1"},
    )
    dt_ms = (time.perf_counter() - t0) * 1000
    assert r_pred.status_code == 200, f"POST /api/predict returned {r_pred.status_code}"
    body = r_pred.json()
    assert body.get("found") is True
    gal = client.get("/api/gallery").json()
    print(
        f"verification stage: enabled={gal['enabled']} ({gal['status']}), "
        f"match_threshold={gal['match_threshold']}, template={gal['template_bytes']} bytes",
        flush=True,
    )
    print(
        f"OK | device={dev} | detector={info['detector']} | ckpt={info['checkpoint']} "
        f"| steady_latency={dt_ms:.1f}ms | sample_p={body['spoof_prob']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Check environment and launch the LiveCheck web demo.")
    ap.add_argument("--ckpt", help="path to FSL checkpoint (.bin); defaults to Release v1_fsl_best_s2022.bin")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--check", action="store_true", help="run an in-process API smoke check and exit")
    ap.add_argument("--no-verify", action="store_true", help="disable the enroll/verify/identify stage")
    ap.add_argument("--match-threshold", type=float, default=None,
                    help="cosine similarity threshold for verification (default 0.70, see seminar2/demo/verify.py)")
    ap.add_argument("--persist-gallery", action="store_true",
                    help="also store templates in seminar2/results/.demo_gallery/ (self-gitignored)")
    a = ap.parse_args()

    check_environment()
    repo = ensure_submodule()
    ckpt = ensure_checkpoint(a.ckpt)

    sys.path.insert(0, str(ROOT / "seminar2" / "demo"))
    sys.path.insert(0, str(ROOT / "seminar2" / "demo" / "web"))
    import infer
    import server
    import torch
    import uvicorn

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    t0 = time.perf_counter()
    model = infer.load(str(repo), str(ckpt), dev)
    import verify

    app = server.create_app(
        model,
        dev,
        ckpt_name=ckpt.name,
        warmup=True,
        embedder=None if a.no_verify else "auto",
        gallery_dir=verify.DEFAULT_GALLERY_DIR if a.persist_gallery else None,
        match_threshold=verify.DEFAULT_MATCH_THRESHOLD if a.match_threshold is None else a.match_threshold,
    )
    print(
        f"Loaded & warmed up in {time.perf_counter() - t0:.2f}s "
        f"(device={dev}, detector={server.INFO['detector']}, ckpt={ckpt.name})",
        flush=True,
    )

    if a.check:
        run_self_check(app, dev)
        return

    print(f"Open http://{a.host}:{a.port} (Ctrl+C to stop)", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
