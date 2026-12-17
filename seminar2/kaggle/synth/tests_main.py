"""Kaggle CPU kernel body: run the repository's pytest suites on a clean Kaggle image (task K1).

The builder (build.py --mode tests) prepends REV (git commit), SUITES ({name: [test files]}) and
TARB64 (base64 tar.gz of the committed files at REV). The kernel installs requirements.txt,
clones docs/UniDefense at 6213c4e (so parity tests run instead of skipping), runs
`pytest -v -rs` once per suite and writes <suite>.log, env.txt and tests_status.json to
/kaggle/working.
"""
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import time

W = "/kaggle/working"
REPO = "/kaggle/tmp/repo"
T0 = time.time()
ST = {"rev": REV, "suites": {}}  # noqa: F821
os.makedirs(REPO, exist_ok=True)


def sh(cmd, timeout=3600, cwd=None, env=None):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd,
                           env={**os.environ, **(env or {})})
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        return -9, f"TIMEOUT after {timeout}s\n" + str(e.stdout or "")


def save():
    ST["wall_min"] = round((time.time() - T0) / 60, 2)
    json.dump(ST, open(f"{W}/tests_status.json", "w"), indent=1)


tarfile.open(fileobj=io.BytesIO(base64.b64decode(TARB64)), mode="r:gz").extractall(REPO)  # noqa: F821
ST["n_files"] = sum(len(f) for _, _, f in os.walk(REPO))
ST["nvidia_smi"] = sh("nvidia-smi -L")[1].strip()[:200]
rc, out = sh(f"pip install -r {REPO}/requirements.txt 2>&1 | tail -15", timeout=2400)
open(f"{W}/pip_requirements.log", "w").write(out)
ST["pip_requirements_rc"] = rc
rc, out = sh("pip install --no-deps facenet-pytorch 2>&1 | tail -3", timeout=600)
ST["pip_facenet_rc"] = rc
rc, out = sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO}/docs/UniDefense && cd {REPO}/docs/UniDefense "
             f"&& git checkout -q 6213c4e && git log -1 --format=%H", timeout=600)
ST["unidefense"] = out.strip()[-120:]
env_txt = sh(f"{sys.executable} -c \"import sys,platform;print('python',sys.version.split()[0],platform.platform());"
             "import importlib\nfor m in ['torch','torchvision','numpy','scipy','sklearn','timm','albumentations','cv2','matplotlib','PIL','pytest','facenet_pytorch']:\n"
             "    try:\n        print(m, importlib.import_module(m).__version__)\n    except Exception as e:\n        print(m, 'MISSING', type(e).__name__)\"")[1]
open(f"{W}/env.txt", "w").write(env_txt)
ST["env"] = env_txt.strip().splitlines()
save()

for name, files in SUITES.items():  # noqa: F821
    t = time.time()
    rc, out = sh(f"{sys.executable} -m pytest -p no:cacheprovider -v -rs " + " ".join(files), cwd=REPO, timeout=5400,
                 env={"PYTHONPATH": REPO, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "MPLBACKEND": "Agg"})
    open(f"{W}/{name}.log", "w").write(out)
    last = [ln for ln in out.strip().splitlines() if ln.startswith("=")][-1:] or [out.strip().splitlines()[-1:]]
    ST["suites"][name] = {"rc": rc, "minutes": round((time.time() - t) / 60, 2), "summary": last}
    print(name, rc, last, flush=True)
    save()
ST["done"] = True
save()
