import base64, json, os, subprocess, sys, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
W = "/kaggle/working"; T = "/kaggle/tmp/v1"; os.makedirs(T + "/demo", exist_ok=True)
FILES = "@@FILES@@"
for name, b in FILES.items():
    open(f"{T}/demo/{name}", "wb").write(base64.b64decode(b))
r = subprocess.run("pip install -q timm==0.9.16 facenet-pytorch --no-deps", shell=True, capture_output=True, text=True)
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
det0 = infer.make_detector(); assert "MTCNN" in type(det0).__name__
changed, nf = [], {}
class Central:
    def detect(self, rgb):
        b, p = det0.detect(rgb)
        if b is None: return b, p
        ok = [i for i, q in enumerate(p) if q is not None and q > 0.9]; self.n = len(ok)
        if not ok: return None, [None]
        H, W_ = rgb.shape[:2]
        c = min(ok, key=lambda i: ((b[i][0] + b[i][2]) / 2 - W_ / 2) ** 2 + ((b[i][1] + b[i][3]) / 2 - H / 2) ** 2)
        big = max(ok, key=lambda i: (b[i][2] - b[i][0]) * (b[i][3] - b[i][1])); self.moved = c != big
        return b[c:c + 1], p[c:c + 1]
det = Central()
emb = verify.FacenetEmbedder("cpu"); vec, fta = {}, []
for k, x in enumerate(imgs):
    im = cv2.imread(f"{root}/{x}")
    _, _, box = infer.crop_with_face_box(im, det)
    nf[x] = getattr(det, "n", 0)
    if getattr(det, "moved", False): changed.append(x)
    if box is None: fta.append(x)
    else: vec[x] = emb.embed(verify.face_for_embedding(im, box))
    if k % 500 == 0: print(k, round(time.time() - t0), "s fta", len(fta), flush=True)
rows = [dict(fold=f, y=y, a=a, b=b, s=(float(np.dot(vec[a], vec[b])) if a in vec and b in vec else None)) for f, y, a, b in pairs]
json.dump(dict(rows=rows, n_faces=nf, changed=changed, fta=fta, n_images=len(imgs), embedder=emb.name, threshold=verify.DEFAULT_MATCH_THRESHOLD, seconds=round(time.time() - t0)), open(f"{W}/scores.json", "w"))
print("DONE", len(rows), "fta", len(fta), round(time.time() - t0), "s")
