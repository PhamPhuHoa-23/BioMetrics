"""Kaggle kernel body for the end-of-term SynthASpoof campaign (built by build.py).

The builder prepends: MODE ("probe" | "boxes" | "train"), RUNS (list of [model, seed]),
PAR (runs in parallel, one per GPU), WORKERS (DataLoader workers per run), STEPS,
DEADLINE_H (watchdog), NUAA_ID (Google Drive id of the NUAA Detectedface archive or None;
never committed), REV (git commit the bundle was taken from) and BUNDLE {repo path: text}.

Outputs in /kaggle/working:
  progress.log           timestamped stages
  status.json            gpu, setup, per-run rc and wall time, nuaa status
  <model>_s<seed>/       results.json, predictions.json.gz, train.log, plots/, *.pt (not pulled)
  probe.json             (probe mode) timings
  synthaspoof_mtcnn_boxes.json.gz (boxes mode)
"""
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time

W = "/kaggle/working"
TMP = "/kaggle/tmp"
REPO = f"{TMP}/repo"
UNI = f"{TMP}/UniDefense"
WEIGHTS = f"{TMP}/resnet18-5c106cde.pth"
T0 = time.time()
CHILDREN = []
STATUS = {"mode": MODE, "rev": REV, "runs": RUNS, "par": PAR, "workers": WORKERS, "steps": STEPS}  # noqa: F821


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {msg}"
    print(line, flush=True)
    with open(f"{W}/progress.log", "a") as fh:
        fh.write(line + "\n")


def save():
    STATUS["wall_h"] = round((time.time() - T0) / 3600, 3)
    json.dump(STATUS, open(f"{W}/status.json", "w"), indent=1)


def sh(cmd, timeout=None, cwd=None):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return -9, "timeout"


def watchdog():
    log("WATCHDOG: deadline reached, killing children and exiting 0 to keep outputs")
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

# ---- hardware guard (fail closed) ----
STATUS["gpu"] = sh("nvidia-smi -L")[1].strip()
STATUS["nproc"] = os.cpu_count()
STATUS["mem"] = sh("free -g | head -2")[1].strip()
log("nvidia-smi -L: " + STATUS["gpu"].replace("\n", " | "))
log(f"nproc={STATUS['nproc']}")
if "GPU" not in STATUS["gpu"]:
    STATUS["abort"] = "no GPU"
    save()
    sys.exit(42)
n_gpu = STATUS["gpu"].count("GPU ")

# ---- bundle from git rev ----
for rel, text in BUNDLE.items():  # noqa: F821
    dst = os.path.join(REPO, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w", encoding="utf-8").write(text)
log(f"bundle written: {len(BUNDLE)} files from rev {REV}")  # noqa: F821

# ---- environment ----
rc, out = sh("pip install -q albumentations==1.4.2 timm==0.9.16 gdown 2>&1 | tail -3", timeout=1200)
STATUS["pip"] = [rc, out.strip()[-400:]]
rc2, out2 = sh("pip install -q facenet-pytorch --no-deps 2>&1 | tail -3", timeout=600)
STATUS["pip_facenet"] = [rc2, out2.strip()[-400:]]
STATUS["versions"] = sh(
    "python -c \"import sys,torch,torchvision,albumentations,timm,cv2;"
    "print(sys.version.split()[0],torch.__version__,torchvision.__version__,albumentations.__version__,timm.__version__,cv2.__version__)\""
)[1].strip()
log("versions: " + STATUS["versions"])
sh(f"wget -q -O {WEIGHTS} https://download.pytorch.org/models/resnet18-5c106cde.pth", timeout=600)
wsize = os.path.getsize(WEIGHTS) if os.path.exists(WEIGHTS) else 0
STATUS["resnet18_bytes"] = wsize
if wsize < 40_000_000:
    STATUS["abort"] = f"resnet18 weights download failed ({wsize} bytes)"
    save()
    sys.exit(1)
rc, out = sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {UNI} && cd {UNI} && git checkout -q 6213c4e && git log -1 --format=%H",
             timeout=600)
STATUS["unidefense"] = out.strip()[-200:]
# DFM / SIM ablation switches (defaults leave the forward pass unchanged; see seminar2/lanes/kiet/patches/test_ablation_switches.py)
ABL = next((p for p in (f"{REPO}/seminar2/lanes/kiet/patches/ablation_switches.py", f"{REPO}/seminar2/patches/ablation_switches.py")
            if os.path.exists(p)), None)
if ABL:
    STATUS["ablation_patch"] = sh(f"{sys.executable} {ABL} {UNI}")[1].strip().splitlines()
zips = sorted(glob.glob("/kaggle/input/**/SynthASpoof.zip", recursive=True))
STATUS["zip"] = zips[:1]
if not zips:
    STATUS["abort"] = "SynthASpoof.zip not found under /kaggle/input"
    save()
    sys.exit(1)
ZIP = zips[0]
log(f"zip: {ZIP} ({os.path.getsize(ZIP) / 1e9:.2f} GB)")

# ---- NUAA (zero-shot cross-data, private Drive archive, as in the NUAA kernels) ----
NUAA_DIR = None
if NUAA_ID and MODE in ("train", "probe"):  # noqa: F821
    rc, out = sh(f"cd {TMP} && python -c \"import gdown; gdown.download(id='{NUAA_ID}', output='nuaa_det.zip', quiet=True)\" "  # noqa: F821
                 f"&& mkdir -p nuaa && cd nuaa && unzip -q -o ../nuaa_det.zip", timeout=1800)
    lists = glob.glob(f"{TMP}/nuaa/**/client_test_face.txt", recursive=True)
    if rc == 0 and lists:
        NUAA_DIR = os.path.dirname(lists[0])
        STATUS["nuaa"] = "ok"
    else:
        STATUS["nuaa"] = f"download/unzip failed rc={rc}: {out.strip()[-300:]}"
else:
    STATUS["nuaa"] = "not configured"
log(f"nuaa: {STATUS['nuaa']}")
save()

PY = sys.executable
TRAIN = f"{REPO}/" + globals().get("TRAIN_SCRIPT", "seminar2/train_synthaspoof.py")
STEP_RE = re.compile(r"step (\d+)/(\d+) \(([0-9.]+)s/step\)")


def train_cmd(model, seed, out_dir, *, steps, boxes=None, workers=4, extra=""):
    c = (f"{PY} {TRAIN} --model {model} --seed {seed} --split-seed 2022 --zip {ZIP} --steps {steps} "
         f"--pretrained {WEIGHTS} --unidefense-repo {UNI} --out-dir {out_dir} --workers {workers}")
    if boxes:
        c += f" --boxes {boxes} --require-boxes --expected-box-keys 103797"
    return c + " " + extra


def launch(cmd, out_dir, gpu):
    os.makedirs(out_dir, exist_ok=True)
    fh = open(f"{out_dir}/train.log", "w")
    # TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD: torch>=2.6 defaults torch.load(weights_only=True), which rejects the
    # legacy-format resnet18-5c106cde.pth inside UniDefense model/modules.py:210 (probe 2026-12-17, fsl_official rc=1);
    # the NUAA kernels set the same variable.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONHASHSEED": "0", "PYTHONPATH": REPO,
           "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
    p = subprocess.Popen(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, env=env)
    CHILDREN.append(p)
    return p, fh


def last_sps(out_dir):
    try:
        txt = open(f"{out_dir}/train.log").read()
    except OSError:
        return None
    m = STEP_RE.findall(txt)
    return float(m[-1][2]) if m else None


def tail(out_dir, n=25):
    try:
        return open(f"{out_dir}/train.log").read().splitlines()[-n:]
    except OSError:
        return []


def run_one(model, seed, out_dir, cmd, gpu=0):
    t = time.time()
    p, fh = launch(cmd, out_dir, gpu)
    rc = p.wait()
    fh.close()
    return {"model": model, "seed": seed, "rc": rc, "wall_min": round((time.time() - t) / 60, 2),
            "sec_per_step": last_sps(out_dir), "tail": tail(out_dir) if rc != 0 else tail(out_dir, 4)}


if MODE == "boxes":  # noqa: F821
    t = time.time()
    rc, out = sh(f"cd {REPO} && {PY} seminar2/data/precompute_synthaspoof_boxes.py --zip {ZIP} "
                 f"--out {W}/synthaspoof_mtcnn_boxes.json.gz --device cuda --batch-size 64 --checkpoint-every 10000",
                 timeout=int(DEADLINE_H * 3600 - 900))  # noqa: F821
    open(f"{W}/boxes.log", "w").write(out)
    STATUS["boxes"] = {"rc": rc, "minutes": round((time.time() - t) / 60, 2), "tail": out.strip().splitlines()[-30:]}
    log(f"boxes rc={rc} in {STATUS['boxes']['minutes']} min")
    save()

elif MODE == "probe":  # noqa: F821
    P = {}
    t = time.time()
    rc, out = sh(f"cd {REPO} && {PY} -c \"import time;t=time.time();from seminar2.data.synthaspoof import index_synthaspoof_zip as f;"
                 f"r,m=f('{ZIP}');print(len(r), round(time.time()-t,1))\"")
    P["index"] = out.strip()[-200:]
    log(f"index: {P['index']}")
    t = time.time()
    rc, out = sh(f"cd {REPO} && {PY} seminar2/data/precompute_synthaspoof_boxes.py --zip {ZIP} --limit 2000 "
                 f"--out {W}/probe_boxes_2000.json.gz --device cuda --batch-size 64 --checkpoint-every 100000", timeout=3600)
    P["boxes_2000"] = {"rc": rc, "seconds": round(time.time() - t, 1), "tail": out.strip().splitlines()[-30:]}
    log(f"boxes 2000: rc={rc} {P['boxes_2000']['seconds']} s")
    STATUS["probe"] = P
    save()
    smoke = "--max-dev-samples 400 --max-test-samples 400 --val-every 50 --log-every 10"
    cd_extra = " --crossdata-root /kaggle/input --crossdata-limit 20" + (f" --nuaa-dir {NUAA_DIR}" if NUAA_DIR else "")
    r = run_one("fsl_core", 2022, f"{W}/smoke_fsl_core", train_cmd("fsl_core", 2022, f"{W}/smoke_fsl_core", steps=50, workers=4,
                                                                  extra=smoke + cd_extra))
    P["smoke_fsl_core_50"] = r
    log(f"smoke fsl_core 50: rc={r['rc']} s/step={r['sec_per_step']} wall={r['wall_min']} min")
    save()
    small = "--max-dev-samples 200 --max-test-samples 200 --val-every 20 --log-every 10"
    for m in ["erm", "fsl_official", "fsl_ablation_base", "fsl_improved",
              "fsl_chroma", "fsl_ampmix", "fsl_cdc", "fsl_ibn_sam", "fsl_patchspec"]:
        r = run_one(m, 2022, f"{W}/smoke_{m}", train_cmd(m, 2022, f"{W}/smoke_{m}", steps=20, workers=4, extra=small))
        P[f"smoke_{m}_20"] = r
        log(f"smoke {m} 20: rc={r['rc']} s/step={r['sec_per_step']} wall={r['wall_min']} min")
        save()
    if n_gpu >= 2:
        ps = []
        for g in (0, 1):
            od = f"{W}/smoke_pair_g{g}"
            ps.append((od,) + launch(train_cmd("fsl_core", 2022 + g, od, steps=50, workers=2, extra=smoke), od, g))
        t = time.time()
        for od, p, fh in ps:
            p.wait()
            fh.close()
        P["pair_fsl_core_50_workers2"] = {"wall_min": round((time.time() - t) / 60, 2),
                                          "sec_per_step": [last_sps(od) for od, _, _ in ps],
                                          "rc": [p.returncode for _, p, _ in ps]}
        log(f"pair: {P['pair_fsl_core_50_workers2']}")
    STATUS["probe"] = P
    save()

else:  # train
    boxes = sorted(glob.glob("/kaggle/input/**/synthaspoof_mtcnn_boxes.json.gz", recursive=True))
    STATUS["boxes_file"] = boxes[:1]
    if not boxes:
        STATUS["abort"] = "boxes file not attached"
        save()
        sys.exit(1)
    extra = "--crossdata-root /kaggle/input" + (f" --nuaa-dir {NUAA_DIR}" if NUAA_DIR else "")
    # RUNS entries: [model, seed] or [model, seed, extra_cli_args, tag]; output folder <tag or model>_s<seed>
    queue = [list(r) + [""] * (4 - len(r)) for r in RUNS]  # noqa: F821
    active = {}
    STATUS["results"] = []
    free = list(range(min(PAR, max(1, n_gpu))))  # noqa: F821
    while queue or active:
        while queue and free:
            g = free.pop(0)
            m, s, run_extra, tag = queue.pop(0)
            od = f"{W}/{tag or m}_s{s}"
            p, fh = launch(train_cmd(m, s, od, steps=STEPS, boxes=boxes[0], workers=WORKERS,  # noqa: F821
                                     extra=f"{extra} {run_extra}"), od, g)
            active[g] = (m, s, od, p, fh, time.time())
            log(f"start {tag or m} s{s} on GPU {g}: {m} {run_extra}")
        time.sleep(30)
        for g in list(active):
            m, s, od, p, fh, t = active[g]
            if p.poll() is None:
                continue
            fh.close()
            r = {"model": m, "seed": s, "gpu": g, "rc": p.returncode, "wall_min": round((time.time() - t) / 60, 2),
                 "sec_per_step": last_sps(od), "tail": tail(od, 30 if p.returncode else 4)}
            STATUS["results"].append(r)
            log(f"done {m} s{s}: rc={r['rc']} wall={r['wall_min']} min s/step={r['sec_per_step']}")
            del active[g]
            free.append(g)
            save()
    save()

log("ALL DONE")
STATUS["done"] = True
save()
