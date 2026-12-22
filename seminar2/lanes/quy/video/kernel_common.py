"""Shared setup for the video kernels (pick_samples, record). Inlined by build_video_kernel.py.

Needs NUAA_ID (prepended at build time, never printed) and two private datasets of the kernel owner:
  bm-quy-repo-bundle  biometrics.bundle (git bundle of the repo) + COMMIT.txt
  bm-quy-nuaa-ckpt    v1_fsl_best_s2022.bin (demo default checkpoint, SHA-256 checked below)
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

T = "/kaggle/tmp/rec"
W = "/kaggle/working"
REPO = f"{T}/BioMetrics"
NUAA_DIR = f"{T}/nuaa"
DEMO_CKPT_SHA = "942e7b1b53881f4ada7b3a62dc6e9d0c87500219cfde077aea9f0965530691e2"
LOG = []


def sh(cmd, check=True, cwd=None, env=None):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd, env={**os.environ, **(env or {})})
    LOG.append({"cmd": cmd[:200], "rc": p.returncode, "tail": (p.stdout + p.stderr)[-800:]})
    if check and p.returncode:
        json.dump(LOG, open(f"{W}/setup_log.json", "w"), indent=1)
        sys.exit(f"failed: {cmd}\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return p.stdout


def find_input(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        sys.exit(f"{name} not found under /kaggle/input")
    return hits[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_nuaa():
    """Download and unzip NUAA Detectedface. Returns the folder that holds the list files."""
    os.makedirs(NUAA_DIR, exist_ok=True)
    sh(f"{sys.executable} -m pip install -q gdown")
    import gdown
    gdown.download(id=NUAA_ID, output=f"{NUAA_DIR}/d.zip", quiet=True)  # noqa: F821
    sh(f"cd {NUAA_DIR} && unzip -q -o d.zip && rm d.zip")
    return os.path.dirname(glob.glob(f"{NUAA_DIR}/**/client_test_face.txt", recursive=True)[0])


def deps():
    sh(f"{sys.executable} -m pip install -q fastapi uvicorn python-multipart")
    sh(f"{sys.executable} -m pip install -q --no-deps facenet-pytorch")


def prepare_repo(clone=True):
    """Clone the bundle and place the demo checkpoint in the demo cache. Used off camera by pick_samples;
    the record kernel types the clone on camera and calls place_demo_ckpt() afterwards."""
    os.makedirs(T, exist_ok=True)
    if clone:
        sh(f"git clone -q {find_input('biometrics.bundle')} {REPO}")
        sh("git submodule update --init -q docs/UniDefense", cwd=REPO)
        sh("python3 seminar2/patches/apply_compat.py docs/UniDefense", cwd=REPO)
    place_demo_ckpt()


def place_demo_ckpt():
    src = find_input("v1_fsl_best_s2022.bin")
    assert sha256(src) == DEMO_CKPT_SHA, "demo checkpoint SHA-256 mismatch"
    cache = f"{REPO}/seminar2/results/.demo_cache"
    os.makedirs(cache, exist_ok=True)
    shutil.copy(src, f"{cache}/v1_fsl_best_s2022.bin")


def start_demo(device="cpu", port=8000, timeout=600):
    log = open(f"{T}/demo_server.log", "w")
    p = subprocess.Popen([sys.executable, "seminar2/demo/run_demo.py", "--device", device, "--port", str(port)],
                         cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            sys.exit("demo server exited:\n" + open(f"{T}/demo_server.log").read()[-3000:])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/gallery", timeout=5) as r:
                g = json.loads(r.read())
            if g.get("enabled"):
                return p, g
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    sys.exit("demo server not ready:\n" + open(f"{T}/demo_server.log").read()[-3000:])


def post(path, fields, image_path, port=8000):
    """multipart POST to the demo API, the same form fields the web page sends."""
    import requests
    with open(image_path, "rb") as f:
        r = requests.post(f"http://127.0.0.1:{port}/api/{path}", data=fields,
                          files={"image": (os.path.basename(image_path), f, "image/jpeg")}, timeout=120)
    return r.status_code, r.json()
