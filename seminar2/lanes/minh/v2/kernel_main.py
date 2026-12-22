import base64, glob, hashlib, json, os, subprocess, sys, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
W = "/kaggle/working"; T = "/kaggle/tmp/v1"; os.makedirs(T + "/demo", exist_ok=True)
FILES = "@@FILES@@"
for name, b in FILES.items():
    open(f"{T}/demo/{name}", "wb").write(base64.b64decode(b))
r = subprocess.run(f"pip install -q timm==0.9.16 facenet-pytorch --no-deps; git clone -q https://github.com/VISION-SJTU/UniDefense {T}/UniDefense && cd {T}/UniDefense && git checkout -q 6213c4e && python {T}/demo/apply_compat.py {T}/UniDefense", shell=True, capture_output=True, text=True)
print(r.stderr[-300:])
sys.path.insert(0, T + "/demo")
import cv2, numpy as np
import infer, verify
t0 = time.time()
SRC = {"lfw.tgz": "https://ndownloader.figshare.com/files/5976018", "pairs.txt": "https://ndownloader.figshare.com/files/5976006"}
for k, u in SRC.items():
    urllib.request.urlretrieve(u, f"{T}/{k}")
with tarfile.open(f"{T}/lfw.tgz") as z:
    z.extractall(T, filter="data")
lines = open(f"{T}/pairs.txt").read().split("\n")
folds, n = map(int, lines[0].split())
pairs, it = [], iter(l for l in lines[1:] if l.strip())
p = lambda who, i: f"{who}/{who}_{int(i):04d}.jpg"
for f in range(folds):
    for _ in range(n):
        a, i, j = next(it).split("\t"); pairs.append((f, 1, p(a, i), p(a, j)))
    for _ in range(n):
        a, i, b, j = next(it).split("\t"); pairs.append((f, 0, p(a, i), p(b, j)))
if os.environ.get("V1_LIMIT"): pairs = pairs[:int(os.environ["V1_LIMIT"])]
root = f"{T}/lfw"; imgs = sorted({x for q in pairs for x in q[2:]})
missing = [x for x in imgs if not os.path.exists(f"{root}/{x}")]
print("pairs", len(pairs), "images", len(imgs), "missing", len(missing), "setup_s", round(time.time() - t0)); assert not missing
ck = glob.glob("/kaggle/input/**/v1_fsl_best_s2022.bin", recursive=True)[0]; assert hashlib.sha256(open(ck, "rb").read()).hexdigest().startswith("942e7b1b53881f4a")
pad = infer.load(f"{T}/UniDefense", ck, "cpu"); sp = {}
det = infer.make_detector(); assert "MTCNN" in type(det).__name__, type(det)
emb = verify.FacenetEmbedder("cpu"); vec, fta = {}, []
for k, x in enumerate(imgs):
    im = cv2.imread(f"{root}/{x}")
    crop, _, box = infer.crop_with_face_box(im, det)
    if box is None: fta.append(x)
    else:
        sp[x] = infer.spoof_prob(pad, crop, "cpu"); vec[x] = emb.embed(verify.face_for_embedding(im, box))
    if k % 500 == 0: print(k, round(time.time() - t0), "s fta", len(fta), flush=True)
rows = [dict(fold=f, y=y, a=a, b=b, s=(float(np.dot(vec[a], vec[b])) if a in vec and b in vec else None)) for f, y, a, b in pairs]
json.dump(dict(rows=rows, spoof_prob=sp, fta=fta, n_images=len(imgs), embedder=emb.name, threshold=verify.DEFAULT_MATCH_THRESHOLD, seconds=round(time.time() - t0)), open(f"{W}/scores.json", "w"))
print("DONE", len(rows), "fta", len(fta), round(time.time() - t0), "s")
