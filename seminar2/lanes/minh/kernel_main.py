"""Kaggle kernel body for lane Minh (M2 smoke, M3 E1). Built by build_kernel.py.

The builder prepends: RUNS ([[model, seed], ...]), STEPS, WORKERS, DEADLINE_H, NUAA_ID (or None),
REV (git commit of the bundled code), EXTRA (extra CLI text for every run), BUNDLE ({repo path: text}).
The MTCNN box file comes from the attached dataset <owner>/bm-minh-boxes (lane Minh data/, sha256 in RUN.md).

Runs go one per GPU in parallel (CUDA_VISIBLE_DEVICES), the rest queue. Outputs in /kaggle/working:
progress.log, status.json, <model>_s<seed>/{results.json,predictions.json.gz,train.log,plots/}.
"""
import glob
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time

W, TMP = "/kaggle/working", "/kaggle/tmp"
REPO, UNI = f"{TMP}/repo", f"{TMP}/UniDefense"
WEIGHTS = f"{TMP}/resnet18-5c106cde.pth"
BOXES = None
T0 = time.time()
CHILDREN = []
STATUS = {"rev": REV, "runs": RUNS, "steps": STEPS, "workers": WORKERS, "extra": EXTRA}  # noqa: F821
STEP_RE = re.compile(r"step (\d+)/(\d+) \(([0-9.]+)s/step\)")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {msg}"
    print(line, flush=True)
    open(f"{W}/progress.log", "a").write(line + "\n")


def save():
    STATUS["wall_h"] = round((time.time() - T0) / 3600, 3)
    json.dump(STATUS, open(f"{W}/status.json", "w"), indent=1)


def sh(cmd, timeout=None):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return -9, "timeout"


def watchdog():
    log("WATCHDOG: deadline reached, killing children, exit 0 to keep outputs")
    for p in CHILDREN:
        try:
            p.kill()
        except Exception:
            pass
    STATUS["watchdog_fired"] = True
    save()
    os._exit(0)


os.makedirs(W, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
wd = threading.Timer(DEADLINE_H * 3600, watchdog)  # noqa: F821
wd.daemon = True
wd.start()

STATUS["gpu"] = sh("nvidia-smi -L")[1].strip()
log("nvidia-smi -L: " + STATUS["gpu"].replace("\n", " | "))
if "GPU" not in STATUS["gpu"] and not globals().get("PROBE"):
    STATUS["abort"] = "no GPU"
    save()
    sys.exit(42)
n_gpu = STATUS["gpu"].count("GPU ")

for rel, text in BUNDLE.items():  # noqa: F821
    dst = os.path.join(REPO, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w", encoding="utf-8").write(text)
log(f"bundle: {len(BUNDLE)} files from rev {REV}")  # noqa: F821
bx = sorted(glob.glob("/kaggle/input/**/synthaspoof_mtcnn_boxes.json*", recursive=True))
if len(bx) != 1:
    STATUS["abort"] = f"expected exactly one attached boxes file, found {len(bx)}"
    save()
    sys.exit(1)
BOXES = bx[0]
STATUS["boxes"] = [BOXES, os.path.getsize(BOXES)]
with (gzip.open(BOXES, "rb") if BOXES.endswith(".gz") else open(BOXES, "rb")) as fh:
    boxes_sha = hashlib.sha256(fh.read()).hexdigest()
STATUS["boxes_sha256"] = boxes_sha
if boxes_sha != BOXES_SHA256:  # noqa: F821
    STATUS["abort"] = "mounted boxes differ from the pre-registered file"
    save()
    sys.exit(1)

rc, out = sh("pip install -q albumentations==1.4.2 timm==0.9.16 gdown 2>&1 | tail -3", timeout=1200)
STATUS["pip"] = [rc, out.strip()[-300:]]
rc, out = sh("pip install -q facenet-pytorch --no-deps 2>&1 | tail -3", timeout=600)
STATUS["pip_facenet"] = [rc, out.strip()[-300:]]
STATUS["versions"] = sh("python -c \"import sys,torch,torchvision,albumentations,timm,cv2;"
                        "print(sys.version.split()[0],torch.__version__,torchvision.__version__,"
                        "albumentations.__version__,timm.__version__,cv2.__version__)\"")[1].strip()
log("versions: " + STATUS["versions"])
sh(f"wget -q -O {WEIGHTS} https://download.pytorch.org/models/resnet18-5c106cde.pth", timeout=600)
if not os.path.exists(WEIGHTS) or os.path.getsize(WEIGHTS) < 40_000_000:
    STATUS["abort"] = "resnet18 weights download failed"
    save()
    sys.exit(1)
rc, out = sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {UNI} && cd {UNI} && git checkout -q 6213c4e "
             f"&& git log -1 --format=%H", timeout=600)
STATUS["unidefense"] = out.strip()[-120:]
ABL = f"{REPO}/seminar2/lanes/kiet/patches/ablation_switches.py"
if os.path.exists(ABL):
    STATUS["ablation_patch"] = sh(f"{sys.executable} {ABL} {UNI}")[1].strip().splitlines()[-3:]
H3P = f"{REPO}/seminar2/lanes/minh/patches/sim_per_sample.py"
if os.path.exists(H3P):
    STATUS["h3_patch"] = sh(f"{sys.executable} {H3P} {UNI}")[1].strip().splitlines()[-2:]
E3P = f"{REPO}/seminar2/lanes/minh/patches/spectral_block.py"
if os.path.exists(E3P):
    STATUS["e3_patch"] = sh(f"{sys.executable} {E3P} {UNI}")[1].strip().splitlines()[-4:]
if "6213c4e" not in STATUS["unidefense"]:
    STATUS["abort"] = f"UniDefense checkout failed: {out.strip()[-200:]}"
    save()
    sys.exit(1)
zips = sorted(glob.glob("/kaggle/input/**/SynthASpoof.zip", recursive=True))
if not zips:
    STATUS["abort"] = "SynthASpoof.zip not found under /kaggle/input"
    save()
    sys.exit(1)
ZIP = zips[0]
STATUS["zip"] = ZIP
log(f"zip: {ZIP} ({os.path.getsize(ZIP) / 1e9:.2f} GB)")

NUAA_DIR = None
if NUAA_ID:  # noqa: F821
    rc, out = sh(f"cd {TMP} && python -c \"import gdown; gdown.download(id='{NUAA_ID}', output='nuaa_det.zip', quiet=True)\" "  # noqa: F821
                 f"&& mkdir -p nuaa && cd nuaa && unzip -q -o ../nuaa_det.zip", timeout=1800)
    lists = glob.glob(f"{TMP}/nuaa/**/client_test_face.txt", recursive=True)
    if rc == 0 and lists:
        NUAA_DIR = os.path.dirname(lists[0])
        STATUS["nuaa"] = "ok"
    else:
        STATUS["nuaa"] = f"failed rc={rc}: {out.strip()[-200:]}"
else:
    STATUS["nuaa"] = "not configured"
log(f"nuaa: {STATUS['nuaa']}")
save()

TRAIN = f"{REPO}/seminar2/train_synthaspoof.py"

if globals().get("PROBE"):
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": REPO, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
    os.makedirs(f"{W}/c1", exist_ok=True)
    STATUS["ffmpeg"] = sh("ffmpeg -version | head -1")[1].strip()
    cmd = (f"{sys.executable} {REPO}/seminar2/lanes/minh/compression_probe.py --unidefense-repo {UNI} --zip {ZIP} "
           f"--boxes {BOXES} --out {W}/c1 > {W}/c1/probe.log 2>&1")
    p = subprocess.Popen(cmd, shell=True, cwd=REPO, env=env)
    CHILDREN.append(p)
    p.wait()
    STATUS["probe_rc"] = p.returncode
    STATUS["probe_tail"] = open(f"{W}/c1/probe.log", errors="ignore").read().splitlines()[-25:]
    STATUS["done"] = True
    save()
    log(f"probe finished rc={p.returncode}")
    sys.exit(p.returncode)

if AUDIT:  # noqa: F821
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": REPO, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
    os.makedirs(f"{W}/audit", exist_ok=True)
    nu = f" --nuaa-dir {NUAA_DIR}" if NUAA_DIR else ""
    cmd = (f"{sys.executable} {REPO}/seminar2/lanes/minh/audit_h2q3.py --unidefense-repo {UNI} --zip {ZIP} --boxes {BOXES} "
           f"--out {W}/audit{nu} > {W}/audit/audit.log 2>&1")
    p = subprocess.Popen(cmd, shell=True, cwd=REPO, env=env)
    CHILDREN.append(p)
    p.wait()
    STATUS["audit_rc"] = p.returncode
    STATUS["audit_tail"] = open(f"{W}/audit/audit.log", errors="ignore").read().splitlines()[-25:]
    STATUS["done"] = True
    save()
    log(f"audit finished rc={p.returncode}")
    sys.exit(p.returncode)


def cmd_for(model, seed, od, run_extra=""):
    c = (f"{sys.executable} {TRAIN} --model {model} --seed {seed} --split-seed 2022 --zip {ZIP} --steps {STEPS} "  # noqa: F821
         f"--pretrained {WEIGHTS} --unidefense-repo {UNI} --out-dir {od} --workers {WORKERS} "  # noqa: F821
         f"--boxes {BOXES} --require-boxes --expected-box-keys 103797 --crossdata-root /kaggle/input")
    if NUAA_DIR:
        c += f" --nuaa-dir {NUAA_DIR}"
    return c + " " + EXTRA + " " + run_extra  # noqa: F821


def step_times(od):
    try:
        txt = open(f"{od}/train.log").read()
    except OSError:
        return {}
    pts = {int(a): float(c) * int(a) for a, _, c in STEP_RE.findall(txt)}
    out = {"last_step": max(pts) if pts else None}
    if 100 in pts and 200 in pts:
        out["s_per_step_101_200"] = round((pts[200] - pts[100]) / 100, 3)
    if pts:
        k = max(pts)
        out["s_per_step_cumulative"] = round(pts[k] / k, 3)
    return out


queue = [list(r) for r in RUNS]  # noqa: F821
active, free = {}, list(range(max(1, n_gpu)))
STATUS["results"] = []
while queue or active:
    while queue and free:
        g = free.pop(0)
        item = queue.pop(0)
        m, s = item[:2]
        tag = item[2] if len(item) > 2 else m
        run_extra = item[3] if len(item) > 3 else ""
        od = f"{W}/{tag}_s{s}"
        os.makedirs(od, exist_ok=True)
        fh = open(f"{od}/train.log", "w")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONHASHSEED": "0", "PYTHONPATH": REPO,
               "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
        p = subprocess.Popen(cmd_for(m, s, od, run_extra), shell=True, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, env=env)
        CHILDREN.append(p)
        active[g] = (tag, s, od, p, fh, time.time())
        log(f"start {tag} s{s} on GPU {g}")
    time.sleep(20)
    for g in list(active):
        m, s, od, p, fh, t = active[g]
        if p.poll() is None:
            continue
        fh.close()
        r = {"model": m, "seed": s, "gpu": g, "rc": p.returncode, "wall_min": round((time.time() - t) / 60, 2),
             **step_times(od)}
        if p.returncode:
            r["tail"] = open(f"{od}/train.log").read().splitlines()[-30:]
        STATUS["results"].append(r)
        log(f"done {m} s{s}: {r}")
        del active[g]
        free.append(g)
        save()
STATUS["done"] = True
save()
log("ALL DONE")
