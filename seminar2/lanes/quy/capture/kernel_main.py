"""Kernel body. The builder prepends RUNS, STEPS, DIAG_ARGS, EXTRA, NUAA_ID, BOXES_SHA256, BUNDLE, SHA256."""
import glob, gzip, hashlib, json, os, subprocess, sys, threading, time

W, TMP = "/kaggle/working", "/kaggle/tmp"
REPO, UNI, R18 = f"{TMP}/repo", f"{TMP}/UniDefense", f"{TMP}/resnet18-5c106cde.pth"
CAP = f"{REPO}/seminar2/lanes/quy/capture"
T0 = time.time()
S = {"runs": RUNS, "steps": STEPS, "bundle_sha256": SHA256, "results": []}
PROCS = []


def save():
    S["wall_h"] = round((time.time() - T0) / 3600, 3)
    json.dump(S, open(f"{W}/status.json", "w"), indent=1)


def log(m):
    print(f"[+{(time.time() - T0) / 60:.1f}m] {m}", flush=True)


def sh(c, timeout=1800):
    p = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + p.stderr).strip()


def die(m):
    S["abort"] = m
    save()
    sys.exit(m)


def stop():
    S["watchdog"] = True
    save()
    [p.kill() for p in PROCS]
    os._exit(0)


os.makedirs(TMP, exist_ok=True)
w = threading.Timer(DEADLINE_H * 3600, stop)
w.daemon = True
w.start()
S["gpu"] = sh("nvidia-smi -L")[1]
n_gpu = S["gpu"].count("GPU ")
if not n_gpu:
    die("no GPU")
for rel, text in BUNDLE.items():
    os.makedirs(os.path.dirname(f"{REPO}/{rel}"), exist_ok=True)
    open(f"{REPO}/{rel}", "w").write(text)
bx = glob.glob("/kaggle/input/**/synthaspoof_mtcnn_boxes.json*", recursive=True)
zp = glob.glob("/kaggle/input/**/SynthASpoof.zip", recursive=True)
if len(bx) != 1 or not zp:
    die(f"inputs missing: boxes {bx} zip {zp}")
if hashlib.sha256((gzip.open if bx[0].endswith(".gz") else open)(bx[0], "rb").read()).hexdigest() != BOXES_SHA256:
    die("boxes differ from the registered file")
S["pip"] = [sh("pip install -q albumentations==1.4.2 timm==0.9.16 gdown 2>&1 | tail -2")[1],
            sh("pip install -q facenet-pytorch --no-deps 2>&1 | tail -2")[1]]
sh(f"wget -q -O {R18} https://download.pytorch.org/models/resnet18-5c106cde.pth")
if not os.path.exists(R18) or os.path.getsize(R18) < 4e7:
    die("resnet18 weights missing")
S["unidefense"] = sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {UNI} && cd {UNI} && git checkout -q 6213c4e && git log -1 --format=%H")[1]
for p in ("kiet/patches/ablation_switches.py", "minh/patches/sim_per_sample.py", "minh/patches/spectral_block.py"):
    rc, o = sh(f"{sys.executable} {REPO}/seminar2/lanes/{p} {UNI}")
    if rc:
        die(f"patch {p}: {o[-300:]}")
rc, o = sh(f"cd {TMP} && python -c \"import gdown; gdown.download(id='{NUAA_ID}', output='n.zip', quiet=True)\" && mkdir -p nuaa && cd nuaa && unzip -q -o ../n.zip")
nl = glob.glob(f"{TMP}/nuaa/**/client_test_face.txt", recursive=True)
if rc or not nl:
    die(f"nuaa rc={rc}")          # no output text: it may contain the Drive id
NUAA = os.path.dirname(nl[0])
S["versions"] = sh("python -c 'import torch,cv2,timm,albumentations as a;print(torch.__version__,cv2.__version__,timm.__version__,a.__version__)'")[1]
rc, o = sh(f"cd {CAP} && {sys.executable} test_bands.py")
S["test_bands"] = o[-200:]
if rc:
    die("band checks failed")
save()
log(f"setup done: {S['gpu']} | {S['versions']}")
ENV = {**os.environ, "PYTHONPATH": REPO, "PYTHONHASHSEED": "0", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
COMMON = f"--unidefense-repo {UNI} --zip {zp[0]} --boxes {bx[0]} --pretrained {R18} --crossdata-root /kaggle/input --nuaa-dir {NUAA}"

queue, active, free = list(RUNS), {}, list(range(n_gpu))
while queue or active:
    while queue and free:
        g = free.pop()
        tag, model, seed, flags = queue.pop(0)
        od = f"{W}/{tag}_s{seed}"
        os.makedirs(od, exist_ok=True)
        fh = open(f"{od}/train.log", "w")
        cmd = (f"exec {sys.executable} {CAP}/train_capture.py {COMMON} --model {model} --seed {seed} --split-seed 2022 --steps {STEPS} --run-tag {tag} "
               f"--out-dir {od} --workers 2 --require-boxes --expected-box-keys 103797 {EXTRA} {flags.replace('@NUAA', NUAA)}")
        p = subprocess.Popen(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, env={**ENV, "CUDA_VISIBLE_DEVICES": str(g)})
        PROCS.append(p)
        active[g] = (tag, seed, od, p, time.time())
        log(f"start {tag} s{seed} gpu{g}")
    time.sleep(10)
    for g, (tag, seed, od, p, t) in list(active.items()):
        if p.poll() is None:
            continue
        r = {"tag": tag, "seed": seed, "rc": p.returncode, "min": round((time.time() - t) / 60, 1)}
        if p.returncode:
            r["tail"] = open(f"{od}/train.log").read().splitlines()[-25:]
        for f in glob.glob(f"{od}/*_best_s*.pt"):
            os.remove(f)
        S["results"].append(r)
        save()
        log(f"done {r}")
        del active[g]
        free.append(g)

os.makedirs(f"{W}/diag", exist_ok=True)
with open(f"{W}/diag/diag.log", "w") as fh:
    p = subprocess.Popen(f"exec {sys.executable} {CAP}/diag.py {COMMON} --ckpt-root {W} --out {W}/diag {DIAG_ARGS}", shell=True, stdout=fh,
                         stderr=subprocess.STDOUT, cwd=REPO, env={**ENV, "CUDA_VISIBLE_DEVICES": "0"})
    PROCS.append(p)
    p.wait()
S["diag_rc"] = p.returncode
S["diag_tail"] = open(f"{W}/diag/diag.log").read().splitlines()[-25:]
S["done"] = True
save()
log(f"diag rc={p.returncode}")
print("\n".join(S["diag_tail"]) if p.returncode else "ALL DONE", flush=True)
