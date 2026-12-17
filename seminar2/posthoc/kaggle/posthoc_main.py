"""Post-hoc study kernel (Kaggle CPU, inference only). Protocol: seminar2/results/posthoc_20261217/PREREG.md.

build.py prepends NUAA_ID (Drive id of the official NUAA Detectedface archive, never stored in the repository),
MODELS (checkpoint names), BUDGET_H and BUNDLE (seminar2/posthoc/core.py as posthoc_core.py, seminar2/demo/infer.py).
For each checkpoint it writes /kaggle/working/ph_<name>.json: item scores of the plain model, AdaBN on all target
crops, AdaBN on each enrollment draw (enrollment scores kept apart, enrolled items never scored), log squared
Mahalanobis distances, and NUAA reference-set scores. No image is written.
Target item list, frame sampling and face crop are copied from seminar2/kaggle/crossdata_main.py (items sorted by
path so every kernel sees the same order).
"""
import glob, json, os, subprocess, sys, time
import numpy as np

T0 = time.time()
W = "/kaggle/working"; REPO = "/kaggle/tmp/UniDefense"; FRAMES = 8; BS = 32
KS, R_DRAWS = (5, 10), 10
os.makedirs("/kaggle/tmp", exist_ok=True)
for n, b in BUNDLE.items():  # noqa: F821
    open(f"/kaggle/tmp/{n}", "w").write(b)
PROG = open(f"{W}/progress.log", "a")


def log(msg):
    PROG.write(f"{time.time() - T0:8.0f}s {msg}\n"); PROG.flush(); print(msg, flush=True)


def sh(c):
    p = subprocess.run(c, shell=True, capture_output=True, text=True); return p.returncode, p.stdout + p.stderr


META = {"models": MODELS, "budget_h": BUDGET_H}  # noqa: F821
META["pip"] = sh("pip install -q timm==0.9.16 facenet-pytorch gdown --no-deps 2>&1 | tail -1")[0]
sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO} && cd {REPO} && git checkout -q 6213c4e")
META["commit"] = sh(f"cd {REPO} && git log -1 --format=%H")[1].strip()
sys.path.insert(0, "/kaggle/tmp")
import cv2, torch, torch.nn as nn, torchvision  # noqa: E402
import infer  # noqa: E402
import posthoc_core as C  # noqa: E402
from facenet_pytorch import MTCNN  # noqa: E402
torch.set_num_threads(os.cpu_count() or 4)
META["threads"] = torch.get_num_threads()
log(f"setup done, threads {META['threads']}")

# ------------------------------------------------------------------ NUAA (train bona fide, reference subsample of test)
rc, out = sh("cd /kaggle/tmp && python -c \"import gdown; gdown.download(id='" + NUAA_ID + "', output='nuaa.zip', quiet=True)\" "  # noqa: F821
             "&& unzip -q -o nuaa.zip")
src = glob.glob("/kaggle/tmp/**/client_train_face.txt", recursive=True)
if rc != 0 or not src:
    META["abort"] = "NUAA download failed"; json.dump(META, open(f"{W}/ph_meta.json", "w")); sys.exit(1)
SRC = os.path.dirname(src[0])


def nuaa_list(name, sub):
    with open(f"{SRC}/{name}.txt", encoding="latin-1") as f:
        return [f"{SRC}/{sub}/" + l.split()[0].replace("\\", "/") for l in f if l.strip()]


def to_u8(img):  # BGR image -> RGB uint8 256x256 (the preprocessing of infer.spoof_prob before normalisation)
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (256, 256))


def load_u8(paths):
    out = []
    for p in paths:
        im = cv2.imread(p)
        if im is not None:
            out.append(to_u8(im))
    return np.stack(out)


train_live = nuaa_list("client_train_face", "ClientFace")
test_live, test_att = nuaa_list("client_test_face", "ClientFace"), nuaa_list("imposter_test_face", "ImposterFace")
rng0 = np.random.default_rng(0)
ref_live = [test_live[i] for i in np.sort(rng0.choice(len(test_live), 500, replace=False))]
ref_att = [test_att[i] for i in np.sort(rng0.choice(len(test_att), 500, replace=False))]
X_TRAIN = load_u8(train_live)
X_REF = load_u8(ref_live + ref_att)
Y_REF = [0] * len(ref_live) + [1] * len(ref_att)
assert len(X_REF) == 1000, len(X_REF)
META["nuaa"] = {"train_live": len(X_TRAIN), "ref": len(X_REF), "test_live_pool": len(test_live), "test_att_pool": len(test_att)}
log(f"NUAA loaded {META['nuaa']}")

# ------------------------------------------------------------------ target items (as crossdata_main.py)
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
    out = [x for x in out if x[0].lower().rsplit(".", 1)[-1] in ("jpg", "jpeg", "png", "mp4", "mov", "3gp")]
    return sorted(out)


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


ITEMS, CROPS = [], []  # CROPS[i] = uint8 array (n_faces, 256, 256, 3)
for path, typ, srcname, sid in items():
    faces = [f for f in (face_crop(x) for x in frames(path)) if f is not None]
    if not faces:
        continue
    ITEMS.append({"file": path.split("/kaggle/input/")[-1], "type": typ, "source": srcname, "id": sid,
                  "subject": C.subject_key(sid, srcname), "n_faces": len(faces)})
    CROPS.append(np.stack([to_u8(f) for f in faces]))
LAB = np.array([0 if it["type"] == "live" else 1 for it in ITEMS])
SUBJ = [it["subject"] for it in ITEMS]
META["target"] = {"n_items": len(ITEMS), "n_live": int((LAB == 0).sum()), "n_attack": int((LAB == 1).sum()),
                  "n_crops": int(sum(len(c) for c in CROPS))}
log(f"target crops done {META['target']}")
DRAWS = {k: [C.draw_enrollment(LAB, SUBJ, k, r) for r in range(R_DRAWS)] for k in KS}
json.dump({**META, "items": ITEMS,
           "draws": {str(k): [{"enroll": e.tolist(), "eval_mask": m.tolist()} for e, m in DRAWS[k]] for k in KS}},
          open(f"{W}/ph_meta.json", "w"), indent=1)


# ------------------------------------------------------------------ models
def tens(u8):
    x = torch.from_numpy(u8.astype(np.float32) / 255.0)
    return ((x - 0.5) / 0.5).permute(0, 3, 1, 2).contiguous()


def load_model(name, path):
    if name.startswith("fsl"):
        m = infer.load(REPO, path, "cpu")
        return m, (lambda mm, x: mm(x)["cls_out"]), m.classifier.fc
    net = torchvision.models.resnet18(); net.fc = nn.Linear(512, 2)
    net.load_state_dict(torch.load(path, map_location="cpu")); net.eval()
    return net, (lambda mm, x: mm(x)), net.fc


@torch.no_grad()
def run(model, fwd, hook, u8, want_feat=False):
    probs, feats = [], []
    for a in range(0, len(u8), BS):
        logits = fwd(model, tens(u8[a:a + BS]))
        probs.append(torch.softmax(logits, 1)[:, 1].numpy())
        if want_feat:
            feats.append(hook.feat.numpy().astype(np.float64))
    return np.concatenate(probs), (np.concatenate(feats) if want_feat else None)


def item_scores(model, fwd, hook, idx, gauss=None):
    """Item score = mean frame spoof prob; u = mean frame log squared Mahalanobis distance (if gauss)."""
    sel = list(idx)
    if not sel:
        return [], []
    allc = np.concatenate([CROPS[i] for i in sel]); p, f = run(model, fwd, hook, allc, want_feat=gauss is not None)
    cuts = np.cumsum([0] + [len(CROPS[i]) for i in sel])
    s = [float(p[a:b].mean()) for a, b in zip(cuts[:-1], cuts[1:])]
    if gauss is None:
        return s, []
    ld = C.log_maha2(gauss, f)
    return s, [float(ld[a:b].mean()) for a, b in zip(cuts[:-1], cuts[1:])]


CKPT = {os.path.basename(f)[:-4]: f for f in sorted(glob.glob("/kaggle/input/**/*_nuaa_*_s*.bin", recursive=True))}
ALL = list(range(len(ITEMS)))
for name in MODELS:  # noqa: F821
    if time.time() - T0 > BUDGET_H * 3600:  # noqa: F821
        log(f"budget reached before {name}"); break
    t1 = time.time()
    model, fwd, lin = load_model(name, CKPT[name]); hook = C.PenultimateHook(lin)
    out = {"name": name, "family": name.split("_")[0], "seed": int(name.rsplit("_s", 1)[1])}
    _, ftr = run(model, fwd, hook, X_TRAIN, want_feat=True)
    gauss = C.fit_gaussian(ftr)
    out["gauss"] = {"n_fit": int(len(ftr)), "dim": int(ftr.shape[1]), "shrinkage": float(gauss.shrinkage_)}
    pr, fr = run(model, fwd, hook, X_REF, want_feat=True)
    out["ref"] = {"y": Y_REF, "s": pr.tolist(), "logd2": C.log_maha2(gauss, fr).tolist()}
    s, u = item_scores(model, fwd, hook, ALL, gauss)
    out["plain"] = {"s": s, "logd2": u}
    log(f"{name} plain done {time.time() - t1:.0f}s")
    # AdaBN on all target crops (transductive reference)
    state = C.adabn(model, C.chunks_min2(tens(np.concatenate(CROPS)), 64), fwd)
    out["adabn_all"] = {"s": item_scores(model, fwd, hook, ALL)[0]}
    model.load_state_dict(state)
    log(f"{name} adabn_all done {time.time() - t1:.0f}s")
    # AdaBN on each enrollment draw
    for k in KS:
        out[f"adabn_k{k}"] = []
        for r, (enr, mask) in enumerate(DRAWS[k]):
            state = C.adabn(model, [tens(np.concatenate([CROPS[i] for i in enr]))], fwd)
            s_enr = item_scores(model, fwd, hook, enr)[0]
            ev = [i for i in ALL if mask[i]]
            s_ev = item_scores(model, fwd, hook, ev)[0]
            model.load_state_dict(state)
            full = [None] * len(ITEMS)
            for i, v in zip(ev, s_ev):
                full[i] = v
            out[f"adabn_k{k}"].append({"r": r, "enroll": enr.tolist(), "enroll_s": s_enr, "s": full})
        log(f"{name} adabn_k{k} done {time.time() - t1:.0f}s")
    # sanity: restored weights reproduce the plain scores
    out["restore_check_maxdiff"] = float(np.max(np.abs(np.array(item_scores(model, fwd, hook, ALL[:5])[0]) - np.array(s[:5]))))
    out["seconds"] = round(time.time() - t1, 1)
    hook.remove()
    json.dump(out, open(f"{W}/ph_{name}.json", "w"))
    log(f"{name} saved, {out['seconds']}s, restore diff {out['restore_check_maxdiff']:.2e}")
log("all done")
