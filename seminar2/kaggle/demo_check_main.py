"""Check the demo path and pick an honest decision threshold (Kaggle kernel body).

Uses the FSL checkpoint from the NUAA kernel (kernel_sources), the demo code
(demo/infer.py), and NUAA Detectedface (NUAA_ID injected by the builder).
1. score every NUAA train and test image with demo.infer.spoof_prob
2. threshold = EER point on the TRAIN split (the threshold uses no test data; note the checkpoint itself
   was selected on the test split by the official engine, and training data are close to memorised)
3. report test HTER / APCER / BPCER at that fixed threshold, plus AUC
4. run the demo CLI on one live and one spoof test image
5. save a grid of test faces with the demo's label for the report
"""
import glob, hashlib, json, os, subprocess, sys
W = "/kaggle/working"; REPO = "/kaggle/tmp/UniDefense"
os.makedirs("/kaggle/tmp", exist_ok=True)
for n, b in BUNDLE.items():  # noqa: F821
    open(f"/kaggle/tmp/{n}", "w").write(b)
def sh(c): p = subprocess.run(c, shell=True, capture_output=True, text=True); return p.returncode, p.stdout + p.stderr
R = {"gpu": sh("nvidia-smi -L")[1].strip()}
sh("pip install -q timm==0.9.16 gdown")
sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO} && cd {REPO} && git checkout -q 6213c4e")
sh(f"cd /kaggle/tmp && python -c \"import gdown; gdown.download(id='{NUAA_ID}', output='d.zip', quiet=True)\" && unzip -q -o d.zip")  # noqa: F821
src = os.path.dirname(glob.glob("/kaggle/tmp/**/client_train_face.txt", recursive=True)[0])
ck = glob.glob("/kaggle/input/**/*fsl_*best_s2022.bin", recursive=True)  # from kernel output or private dataset
R["ckpt"] = ck
if not ck:
    json.dump(R, open(f"{W}/demo_check.json", "w"), indent=1); sys.exit(1)
R["ckpt_sha256"] = hashlib.sha256(open(ck[0], "rb").read()).hexdigest()
sys.path.insert(0, "/kaggle/tmp")
import cv2, numpy as np, torch  # noqa: E402
import infer  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
dev = "cuda" if torch.cuda.is_available() else "cpu"
R["device"] = dev
model = infer.load(REPO, ck[0], dev)
def scores(split):
    out = []
    for lab, (name, sub) in enumerate((("client", "ClientFace"), ("imposter", "ImposterFace"))):
        for l in open(f"{src}/{name}_{split}_face.txt", encoding="latin-1"):
            if l.strip():
                rel = l.split()[0].replace("\\", "/")
                out.append((f"{src}/{sub}/{rel}", lab, infer.spoof_prob(model, cv2.imread(f"{src}/{sub}/{rel}"), dev)))
    return out
tr, te = scores("train"), scores("test")
json.dump({n: [[os.path.relpath(f, src), y, s] for f, y, s in rows] for n, rows in (("train", tr), ("test", te))},
          open(f"{W}/demo_scores.json", "w"))
def eer_thr(rows, drop=False):
    y = np.array([r[1] for r in rows]); s = np.array([r[2] for r in rows])
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=drop); i = np.argmin(np.abs((1 - tpr) - fpr)); return float(thr[i])
def at(rows, t):
    y = np.array([r[1] for r in rows]); s = np.array([r[2] for r in rows]); pred = (s >= t).astype(int)  # roc_curve thresholds use >=
    apcer = float(((pred == 0) & (y == 1)).sum() / (y == 1).sum()); bpcer = float(((pred == 1) & (y == 0)).sum() / (y == 0).sum())
    return {"apcer": apcer, "bpcer": bpcer, "hter": (apcer + bpcer) / 2, "auc": float(roc_auc_score(y, s))}
t_train = eer_thr(tr)
R["threshold_from_train_eer"] = t_train
R["threshold_old_rule_drop_intermediate"] = eer_thr(tr, drop=True)
R["train_at_train_thr"] = at(tr, t_train)
R["test_at_train_thr"] = at(te, t_train)
R["test_at_0.5"] = at(te, 0.5)
R["test_at_test_eer_thr_(optimistic)"] = at(te, eer_thr(te))
live = next(r for r in te if r[1] == 0); spoof = next(r for r in te if r[1] == 1)
for tag, r in (("live", live), ("spoof", spoof)):
    rc, out = sh(f"cd /kaggle/tmp && python infer.py --repo {REPO} --ckpt {ck[0]} --image '{r[0]}' --no-detect --threshold {t_train:.4f}")
    R[f"cli_{tag}"] = {"rc": rc, "out": out.strip().splitlines()[-1:]}
rng = np.random.default_rng(0); pick = [te[i] for i in rng.choice(len(te), 12, replace=False)]
tiles = []
for path, lab, s in pick:
    im = cv2.resize(cv2.imread(path), (160, 160)); ok = (s >= t_train) == bool(lab)
    cv2.putText(im, f"{'SPOOF' if s >= t_train else 'LIVE'} {s:.2f}", (4, 18), 0, 0.5, (0, 200, 0) if ok else (0, 0, 255), 2)
    cv2.putText(im, f"gt {'spoof' if lab else 'live'}", (4, 152), 0, 0.45, (255, 255, 255), 1); tiles.append(im)
cv2.imwrite(f"{W}/demo_grid.jpg", np.vstack([np.hstack(tiles[i:i + 6]) for i in (0, 6)]))
json.dump(R, open(f"{W}/demo_check.json", "w"), indent=1)
print(json.dumps(R, indent=1))
