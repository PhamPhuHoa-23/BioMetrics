"""Q3: does an image's FSL score depend on the other images in its batch?

Suspected cause, in the original code (docs/UniDefense/model/fsl.py:256, FSL.attention_corr):
    style_resi = style_resi / style_resi.max()
The maximum is taken over the whole batch, so the SIM weights of one image change with its neighbours.

Setup (NUAA, group checkpoints of seed 2022 from Release checkpoints-nuaa-20261113, final step):
  targets   100 NUAA test images, 50 live (client) + 50 photo (imposter), drawn with seed 2022
  alone     each target scored in a batch of 1
  contexts  each target scored in a batch of 96: 32 targets + 64 fillers, fillers drawn from the rest of the
            NUAA test set (never a target), filler type = mixed (32 live + 32 photo), all live, or all photo;
            plus "targets only" (batches made of targets alone, like the earlier check)
  arms      fsl            released FSL, eval mode
            fsl_per_sample same weights, SIM divided by each image's own maximum (cause check, not a new model)
            erm            ResNet-18 baseline, eval mode (control: should not depend on the batch at all)
Score = softmax probability of class 1 (attack), as in the group's demo. Model in eval mode, no gradient.

Reported per arm and context, against "alone": largest and mean |score change|, Spearman rank correlation,
AUC alone vs AUC in context, decisions flipped at 0.5 and at the EER threshold of the alone scores.

Kaggle only (needs NUAA, UniDefense and the checkpoints): build with build_kernel.py --task q3.
"""
import json
import os
import random
import subprocess
import sys

W, T = "/kaggle/working", "/kaggle/tmp"
REPO, COMMIT = f"{T}/UniDefense", "6213c4e7cf932c2bedd27711bac0df6a0fa08afb"
SEED, N_T, BATCH, PER_BATCH = 2022, 100, 96, 32


def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"failed: {cmd}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p.stdout


sh(f"git clone -q https://github.com/VISION-SJTU/UniDefense {REPO} && cd {REPO} && git checkout -q {COMMIT}")
sh(f"{sys.executable} -m pip install -q gdown")
import gdown  # noqa: E402

os.makedirs(f"{T}/nuaa", exist_ok=True)
gdown.download(id=NUAA_ID, output=f"{T}/nuaa/d.zip", quiet=True)  # noqa: F821
sh(f"cd {T}/nuaa && unzip -q -o d.zip")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, REPO)
from model.fsl import FSL  # noqa: E402

torch.set_num_threads(os.cpu_count() or 4)
torch.set_grad_enabled(False)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---- data: NUAA test lists only ----
root = sh(f"dirname $(find {T}/nuaa -name client_test_face.txt | head -1)").strip()


def read_list(name):
    with open(f"{root}/{name}_test_face.txt", encoding="latin-1") as f:
        return [l.split()[0].replace("\\", "/") for l in f if l.strip()]


pool = {"live": [f"{root}/ClientFace/{r}" for r in read_list("client")],
        "photo": [f"{root}/ImposterFace/{r}" for r in read_list("imposter")]}
rng = random.Random(SEED)
targets = [(p, 0) for p in rng.sample(pool["live"], N_T // 2)] + [(p, 1) for p in rng.sample(pool["photo"], N_T // 2)]
rng.shuffle(targets)
tset = {p for p, _ in targets}
rest = {k: [p for p in v if p not in tset] for k, v in pool.items()}


def load(path):  # same as the OCIM test transform used for NUAA: whole detected-face image, Resize 256, [-1, 1]
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return torch.from_numpy((img - 0.5) / 0.5).permute(2, 0, 1)


X = torch.stack([load(p) for p, _ in targets])
y = np.array([l for _, l in targets])


def fillers(kind, n, r):
    if kind == "mixed":
        return r.sample(rest["live"], n // 2) + r.sample(rest["photo"], n - n // 2)
    return r.sample(rest[kind], n)


# fillers are drawn once per (context, chunk) and reused by every arm, so arms see identical batches
chunks = [list(range(i, min(i + PER_BATCH, N_T))) for i in range(0, N_T, PER_BATCH)]
fr = random.Random(SEED + 1)
FILL = {ctx: [torch.stack([load(p) for p in fillers(ctx, BATCH - len(c), fr)]) for c in chunks]
        for ctx in ("mixed", "live", "photo")}

# ---- models ----
import glob  # noqa: E402
CKPT = os.path.dirname(glob.glob("/kaggle/input/**/v2_fsl_final_s2022.bin", recursive=True)[0])
def load_fsl():
    m = FSL(num_classes=2, mid_depth=256, drop_rate=0.5, freq_norm="ortho", patch_size=16, mc_steps=3, pretrained=None)
    sd = torch.load(f"{CKPT}/v2_fsl_final_s2022.bin", map_location="cpu", weights_only=False)["model"]
    m.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    return m.eval().to(dev)


def per_sample_corr(self, mid_ext, mid_rec, shape):  # attention_corr with one change: per-image maximum
    import torch.nn.functional as F
    mid_ext_ds = F.interpolate(mid_ext, size=shape[-2:], mode='bilinear', align_corners=True)
    mid_rec_ds = F.interpolate(mid_rec, size=shape[-2:], mode='bilinear', align_corners=True)
    style_resi = torch.abs(self.spat2freq(self.theta(mid_ext_ds)) - self.spat2freq(self.phi(mid_rec_ds)))
    style_resi = torch.softmax(torch.mean(style_resi, dim=[-2, -1]), dim=-1)
    style_resi = style_resi / style_resi.max(dim=-1, keepdim=True).values
    return 1. - style_resi


def load_erm():
    net = torchvision.models.resnet18()
    net.fc = torch.nn.Linear(512, 2)
    net.load_state_dict(torch.load(f"{CKPT}/v2_erm_final_s2022.bin", map_location="cpu", weights_only=False))
    return net.eval().to(dev)


fsl = load_fsl()
fsl_ps = load_fsl()
fsl_ps.attention_corr = per_sample_corr.__get__(fsl_ps)
erm = load_erm()
ARMS = {"fsl": lambda x: fsl(x)["cls_out"], "fsl_per_sample": lambda x: fsl_ps(x)["cls_out"], "erm": erm}
src = open(f"{REPO}/model/fsl.py").read().splitlines()
assert src[255].strip() == "style_resi = style_resi / style_resi.max()", src[255]


def score(f, x):
    return torch.softmax(f(x.to(dev)), 1)[:, 1].double().cpu().numpy()


def eer_threshold(s):
    # keep every threshold: by default scikit-learn drops some, and the smallest |APCER - BPCER| can be among them
    fpr, tpr, th = roc_curve(y, s, drop_intermediate=False)
    return float(th[np.nanargmin(np.abs(fpr - (1 - tpr)))])


R = {"setup": {"targets": N_T, "live": int((y == 0).sum()), "photo": int((y == 1).sum()), "batch": BATCH,
               "targets_per_batch": PER_BATCH, "seed": SEED, "device": dev, "unidefense_commit": COMMIT,
               "checkpoints": ["v2_fsl_final_s2022.bin", "v2_erm_final_s2022.bin"],
               "line_256_checked": src[255].strip()}, "arms": {}}
for arm, f in ARMS.items():
    alone = np.concatenate([score(f, X[i:i + 1]) for i in range(N_T)])
    ctx_scores = {}
    for ctx in ("mixed", "live", "photo"):
        s = np.zeros(N_T)
        for c, fill in zip(chunks, FILL[ctx]):
            s[c] = score(f, torch.cat([X[c], fill]))[:len(c)]
        ctx_scores[ctx] = s
    s = np.zeros(N_T)
    order = list(range(N_T))  # targets only: batches of up to 96 targets
    for i in range(0, N_T, BATCH):
        idx = order[i:i + BATCH]
        s[idx] = score(f, X[idx])
    ctx_scores["targets_only"] = s
    th = eer_threshold(alone)
    out = {"alone": {"auc": float(roc_auc_score(y, alone)), "eer_threshold": th}, "contexts": {}}
    for ctx, s in ctx_scores.items():
        d = np.abs(s - alone)
        out["contexts"][ctx] = {
            "max_abs_change": float(d.max()), "mean_abs_change": float(d.mean()),
            "max_abs_change_live": float(d[y == 0].max()), "max_abs_change_photo": float(d[y == 1].max()),
            "spearman_vs_alone": float(spearmanr(alone, s).correlation),
            "auc": float(roc_auc_score(y, s)), "auc_change": float(roc_auc_score(y, s) - out["alone"]["auc"]),
            "flips_at_0.5": int(((alone >= 0.5) != (s >= 0.5)).sum()),
            "flips_at_alone_eer_threshold": int(((alone >= th) != (s >= th)).sum()),
        }
    out["scores"] = {"alone": alone.round(6).tolist(), **{k: v.round(6).tolist() for k, v in ctx_scores.items()}}
    R["arms"][arm] = out
    print(arm, json.dumps(out["contexts"], indent=1))
R["labels"] = y.tolist()
json.dump(R, open(f"{W}/q3_sim_batch.json", "w"), indent=1)
