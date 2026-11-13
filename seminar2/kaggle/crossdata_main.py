"""Cross-dataset test of the NUAA-trained FSL checkpoint on open, owner-published
anti-spoofing samples (Kaggle CPU kernel body; inference only).

Datasets (published on Kaggle by their owners, non-commercial licences; never
redistributed by this project):
  tapakah68/anti-spoofing                        Unidata, CC BY-NC-ND 4.0: live selfie, live video, A4 printout, cut-out printout, replay
  trainingdatapro/anti-spoofing-live             Unidata, CC BY-NC-ND 4.0: live selfie + live video
  tapakah68/monitors-replay-attacks-dataset      Unidata, CC BY-NC-ND 4.0: replay on monitors
  axondata/liveness-detection-real-and-display-attacks-5k   Axon Labs, CC BY-NC 4.0: real selfie, screen replay
  axondata/3d-mannequin-dataset-for-liveness-detection      Axon Labs, CC BY-NC 4.0: 3D mannequin faces
Preprocessing as in the paper's supplementary: MTCNN, largest face, box enlarged 1.3x,
resize 256, normalise to [-1, 1]. Videos: FRAMES evenly spaced frames, score = mean over
frames with a face (the engine also averages per video). Threshold 0.057 = EER point on
the NUAA training split; 0.5 also reported. Metrics per attack type (ISO/IEC 30107-3):
APCER per presentation-attack instrument species, BPCER on live, AUC live vs each type.
"""
import glob, json, os, subprocess, sys
import numpy as np
W = "/kaggle/working"; REPO = "/kaggle/tmp/UniDefense"; FRAMES = 8; THRS = (0.057, 0.5)
os.makedirs("/kaggle/tmp", exist_ok=True)
for n, b in BUNDLE.items():  # noqa: F821
    open(f"/kaggle/tmp/{n}", "w").write(b)
def sh(c): p = subprocess.run(c, shell=True, capture_output=True, text=True); return p.returncode, p.stdout + p.stderr
R = {"frames_per_video": FRAMES}
R["pip"] = sh("pip install -q timm==0.9.16 facenet-pytorch --no-deps 2>&1 | tail -1")[0]
sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO} && cd {REPO} && git checkout -q 6213c4e")
sys.path.insert(0, "/kaggle/tmp")
import cv2, torch  # noqa: E402
import infer  # noqa: E402
from facenet_pytorch import MTCNN  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
import torch.nn as nn, torchvision  # noqa: E402


def load_erm(path):
    net = torchvision.models.resnet18(); net.fc = nn.Linear(512, 2)
    net.load_state_dict(torch.load(path, map_location="cpu")); return net.eval()


@torch.no_grad()
def erm_prob(net, face):
    img = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), (256, 256)).astype(np.float32) / 255.0
    x = torch.from_numpy((img - 0.5) / 0.5).permute(2, 0, 1)[None]
    return torch.softmax(net(x), 1)[0, 1].item()  # class 1 = attack, as in the training lists


# every NUAA-trained checkpoint found in the attached datasets: FSL and ResNet-18, code-rule and last step
MODELS = {}
# names: {fsl,fslk4,erm}_nuaa_{best,final}_s{seed}; fslk4 files are renamed before upload so seeds do not collide
CKPT = {}
for f in sorted(glob.glob("/kaggle/input/**/*_nuaa_*_s*.bin", recursive=True)):
    CKPT.setdefault(os.path.basename(f)[:-4], f)
for name, path in CKPT.items():
    m = infer.load(REPO, path, "cpu") if name.startswith("fsl") else load_erm(path)
    MODELS[name] = (lambda f, m=m: infer.spoof_prob(m, f, "cpu")) if name.startswith("fsl") else (lambda f, m=m: erm_prob(m, f))
R["models"] = list(MODELS)
PRIMARY = "fsl_nuaa_best_s2022"
det = MTCNN(keep_all=True, device="cpu")


def root(slug):
    c = [p for p in glob.glob("/kaggle/input/**/", recursive=True) if p.rstrip("/").endswith(slug)]
    return c[0] if c else None


def items():
    out, seen_live = [], set()
    r = root("anti-spoofing")
    if r:
        for f in glob.glob(r + "**/*.*", recursive=True):
            low = f.lower(); sid = os.path.basename(f).split("__")[0].split(".")[0]
            if "/live_selfie/" in low: out.append((f, "live", "unidata_antispoofing", sid + "_selfie"))
            elif "/live_video/" in low: out.append((f, "live", "unidata_antispoofing", sid + "_video"))
            elif "/cut-out printouts/" in low: out.append((f, "print_cutout", "unidata_antispoofing", sid))
            elif "/printouts/" in low: out.append((f, "print_a4", "unidata_antispoofing", sid))
            elif "/replay/" in low: out.append((f, "replay_screen", "unidata_antispoofing", sid))
        seen_live = {x[3] for x in out if x[1] == "live"}
    r = root("anti-spoofing-live")
    if r:
        for f in glob.glob(r + "samples/*/*.*"):
            sid = os.path.basename(os.path.dirname(f)); kind = "_selfie" if "selfie" in f else "_video"
            if sid + kind not in seen_live:
                out.append((f, "live", "unidata_live", sid + kind))
    r = root("monitors-replay-attacks-dataset")
    if r:
        out += [(f, "replay_screen", "unidata_monitors", os.path.basename(f)) for f in glob.glob(r + "attacks/*.*")]
    r = root("liveness-detection-real-and-display-attacks-5k")
    if r:
        out += [(f, "live", "axon_replay", os.path.basename(f)) for f in glob.glob(r + "**/Real/*.*", recursive=True)]
        out += [(f, "replay_screen", "axon_replay", os.path.basename(f)) for f in glob.glob(r + "**/Screen/*.*", recursive=True)]
    r = root("3d-mannequin-dataset-for-liveness-detection")
    if r:
        out += [(f, "mask_3d_mannequin", "axon_mannequin", os.path.basename(f)) for f in glob.glob(r + "**/*.jpg", recursive=True)]
    return [x for x in out if x[0].lower().rsplit(".", 1)[-1] in ("jpg", "jpeg", "png", "mp4", "mov", "3gp")]


def frames(path):
    if path.lower().rsplit(".", 1)[-1] in ("jpg", "jpeg", "png"):
        im = cv2.imread(path)
        return [im] if im is not None else []
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1; out = []
    for i in np.linspace(0, n - 1, FRAMES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
        if ok: out.append(f)
    cap.release(); return out


def face_crop(img):
    for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
        im = img if rot is None else cv2.rotate(img, rot)
        h, w = im.shape[:2]; s = 960 / max(h, w)
        small = cv2.resize(im, (int(w * s), int(h * s))) if s < 1 else im
        boxes, probs = det.detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        if boxes is not None and probs is not None and max(probs) > 0.9:
            x1, y1, x2, y2 = (boxes[int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))] / (s if s < 1 else 1))
            cx, cy, r = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.3 / 2
            a, b, c, d = int(max(0, cx - r)), int(max(0, cy - r)), int(min(w, cx + r)), int(min(h, cy + r))
            if c > a and d > b: return im[b:d, a:c]
    return None


rows = []
for path, typ, src, sid in items():
    faces = [f for f in (face_crop(x) for x in frames(path)) if f is not None]
    sc = {n: (float(np.mean([fn(f) for f in faces])) if faces else None) for n, fn in MODELS.items()}
    rows.append({"file": path.split("/kaggle/input/")[-1], "type": typ, "source": src, "id": sid,
                 "n_faces": len(faces), "score": sc.get(PRIMARY), "scores": sc})
    print(typ, src, len(faces), sc, flush=True)
R["items"] = rows
per_model = {}
for n in MODELS:
    okn = [r for r in rows if r["scores"][n] is not None]
    lv = [r["scores"][n] for r in okn if r["type"] == "live"]
    per_model[n] = {}
    for typ in sorted({r["type"] for r in okn} - {"live"}) + ["all_attacks"]:
        at = [r["scores"][n] for r in okn if r["type"] != "live" and (typ == "all_attacks" or r["type"] == typ)]
        per_model[n][typ] = {"n": len(at), "auc_vs_live": float(roc_auc_score([0] * len(lv) + [1] * len(at), lv + at)),
                             "apcer@0.5": float(np.mean([s < 0.5 for s in at]))}
    per_model[n]["live"] = {"n": len(lv), "bpcer@0.5": float(np.mean([s >= 0.5 for s in lv]))}
R["per_model"] = per_model
ok = [r for r in rows if r["score"] is not None]
R["no_face"] = [r["file"] for r in rows if r["score"] is None]
live = [r["score"] for r in ok if r["type"] == "live"]
summary = {"live": {"n": len(live), "mean_score": float(np.mean(live)) if live else None,
                    **{f"bpcer@{t}": float(np.mean([s >= t for s in live])) for t in THRS}}}
for typ in sorted({r["type"] for r in ok} - {"live"}):
    sc = [r["score"] for r in ok if r["type"] == typ]
    summary[typ] = {"n": len(sc), "mean_score": float(np.mean(sc)),
                    **{f"apcer@{t}": float(np.mean([s < t for s in sc])) for t in THRS},
                    "auc_vs_live": float(roc_auc_score([0] * len(live) + [1] * len(sc), live + sc)) if live else None}
allatk = [r["score"] for r in ok if r["type"] != "live"]
summary["all_attacks"] = {"n": len(allatk), **{f"apcer@{t}": float(np.mean([s < t for s in allatk])) for t in THRS},
                          "auc_vs_live": float(roc_auc_score([0] * len(live) + [1] * len(allatk), live + allatk))}
for t in THRS:
    summary[f"worst_apcer@{t}"] = max(v[f"apcer@{t}"] for k, v in summary.items() if isinstance(v, dict) and f"apcer@{t}" in v and k != "all_attacks")
R["summary"] = summary
json.dump(R, open(f"{W}/crossdata_results.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
