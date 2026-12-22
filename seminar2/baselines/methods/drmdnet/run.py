"""DR-MD-Net (Wang et al., CVPR 2020, "Cross-domain face presentation attack detection via multi-domain disentangled representation learning") on the leave-one-dataset-out protocol.
NO CODE IS PUBLIC: this is OUR REDUCED RE-IMPLEMENTATION FROM THE PAPER (arXiv 2004.01959). Say so in the report ("tự cài lại theo bài báo, bản rút gọn"). It keeps the structure that defines the method and drops the GANs.
KEPT: per source domain a PAD encoder (live/attack) and an ID encoder (subject identity: parsed from the video names of MSU / CASIA / OULU / NUAA) (ResNet-18, 512-d); MD-Net stage with CROSS-DOMAIN features
U_A = [PAD features of A's images from the OTHER domains' PAD encoders] ++ [A's own ID feature] (Eqs. 4-6, extended to three sources by concatenating the two other PAD encoders), live/attack classifier F_A on U_A (Eq. 7),
L1 reconstruction of A's image from U_A by a per-domain decoder (Eq. 8), multi-task sum; final F_MD on the concatenated PAD features of all PAD encoders, which is the test-time classifier (score = softmax[:, 1]).
DROPPED / CHANGED (state it): the generators and the adversarial real/fake head of DR-Net (stage 1 here is plain supervised training of each PAD encoder on live/attack and each ID encoder on identity); input and reconstruction at 128x128 / 64x64 instead of 256x256;
the paper does not give widths, batch or loss weights (we use equal weights, batch 16 per domain), nor whether the encoders start from ImageNet (we do), nor whether F_MD is trained with frozen encoders (we freeze them). Stage 1: 800 steps, lr 1e-4; stage 2: 1200 steps, encoders lr 1e-5 and decoders / classifiers 1e-4 (paper: Adam, 1e-5 and 1e-4), F_MD: 600 steps lr 1e-3.
"""
import itertools, re, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("DR-MD-Net", steps=0, batch=16)
ap.add_argument("--s1", type=int, default=800)
ap.add_argument("--s2", type=int, default=1200)
ap.add_argument("--s3", type=int, default=600)
args = ap.parse_args()
if not args.weights:
    sys.exit("--weights resnet18-*.pth is required")
dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke)
S1, S2, S3 = (1, 1, 1) if args.smoke else (args.s1, args.s2, args.s3)
bs = 4 if args.smoke else args.batch
K = 3
RES = 128


def subject(video, src):
    v = str(video)
    if src == "msu":
        m = re.search(r"client(\d+)", v)
    elif src == "casia":
        m = re.match(r"casia/(\d+)_", v)
    elif src == "oulu":
        m = re.match(r"oulu/\d+_\d+_(\d+)_", v)
    else:
        m = re.match(r"nuaa/(\d+)/", v)
    return int(m.group(1)) if m else -1


ids = np.full(split.n, -1, np.int64)
n_id = []
for di, s in enumerate(split.domains):
    sel = np.where(split.source == s)[0]
    subs = np.array([subject(v, s) for v in split.video[sel]])
    u = {k: i for i, k in enumerate(sorted(set(subs.tolist())))}
    ids[sel] = [u[k] for k in subs]
    n_id.append(len(u))
print("subjects per source domain:", dict(zip(split.domains, n_id)), flush=True)


def enc():
    r = torchvision.models.resnet18(); r.load_state_dict(torch.load(args.weights, map_location="cpu")); r.fc = nn.Identity(); return r.to(dev)


E_pad = nn.ModuleList([enc() for _ in range(K)]); E_id = nn.ModuleList([enc() for _ in range(K)])
cls_pad = nn.ModuleList([nn.Linear(512, 2) for _ in range(K)]).to(dev)
cls_id = nn.ModuleList([nn.Linear(512, n_id[i]) for i in range(K)]).to(dev)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def load(idx, train):
    x = torch.from_numpy(np.ascontiguousarray(split.x[idx])).to(dev).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=(RES, RES), mode="bilinear", align_corners=False, antialias=True)
    if train:
        x = torch.where((torch.rand(len(idx), device=dev) < 0.5).view(-1, 1, 1, 1), x.flip(-1), x)
    return x


def nrm(x):
    return (x - MEAN) / STD


def domain_batch(di):
    return np.concatenate([split.draw((di, 1), bs // 2), split.draw((di, 0), bs // 2)])


t0 = time.time()
# stage 1: per-domain PAD / ID encoders (supervised; the GAN part of DR-Net is dropped)
opt1 = torch.optim.Adam(itertools.chain(E_pad.parameters(), E_id.parameters(), cls_pad.parameters(), cls_id.parameters()), lr=1e-4)
for m in (E_pad, E_id):
    m.train()
for it in range(S1):
    loss = 0
    for di in range(K):
        idx = domain_batch(di); x = nrm(load(idx, True))
        loss = loss + F.cross_entropy(cls_pad[di](E_pad[di](x)), torch.from_numpy(split.label[idx]).long().to(dev)) \
                    + F.cross_entropy(cls_id[di](E_id[di](x)), torch.from_numpy(ids[idx]).long().to(dev))
    opt1.zero_grad(); loss.backward(); opt1.step()
    if it % 100 == 0:
        print(f"stage1 it {it}/{S1} loss {loss.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)

# stage 2: MD-Net with cross-domain features
UD = 512 * K                                  # (K-1) other PAD features + own ID feature
F_i = nn.ModuleList([nn.Linear(UD, 2) for _ in range(K)]).to(dev)
fc_dec = nn.ModuleList([nn.Linear(UD, 512 * 2 * 2) for _ in range(K)]).to(dev)


def dec():
    L, c = [], 512
    for o in (256, 128, 64, 32):
        L += [nn.ConvTranspose2d(c, o, 4, 2, 1), nn.ReLU(True)]; c = o
    L += [nn.ConvTranspose2d(c, 3, 4, 2, 1), nn.Sigmoid()]                # 2 -> 64
    return nn.Sequential(*L)


dec_i = nn.ModuleList([dec() for _ in range(K)]).to(dev)
opt2 = torch.optim.Adam([{"params": itertools.chain(E_pad.parameters(), E_id.parameters()), "lr": 1e-5},
                         {"params": itertools.chain(F_i.parameters(), fc_dec.parameters(), dec_i.parameters()), "lr": 1e-4}])
for it in range(S2):
    loss = 0
    for di in range(K):
        idx = domain_batch(di); xr = load(idx, True); x = nrm(xr)
        y = torch.from_numpy(split.label[idx]).long().to(dev)
        P = torch.cat([E_pad[j](x) for j in range(K) if j != di], 1)
        U = torch.cat([P, E_id[di](x)], 1)
        loss = loss + F.cross_entropy(F_i[di](U), y)
        rec = dec_i[di](fc_dec[di](U).view(-1, 512, 2, 2))
        loss = loss + F.l1_loss(rec, F.interpolate(xr, size=(64, 64), mode="area"))
    opt2.zero_grad(); loss.backward(); opt2.step()
    if it % 100 == 0:
        print(f"stage2 it {it}/{S2} loss {loss.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)

# final classifier F_MD on the concatenated PAD features of every PAD encoder (encoders frozen)
for m in E_pad:
    m.eval(); m.requires_grad_(False)
F_md = nn.Linear(512 * K, 2).to(dev)
opt3 = torch.optim.Adam(F_md.parameters(), lr=1e-3)
tr_idx = np.concatenate([split.groups[g] for g in sorted(split.groups)])
lab_tr = split.label[tr_idx]
w = np.where(lab_tr == 1, 1.0 / max(1, (lab_tr == 1).sum()), 1.0 / max(1, (lab_tr == 0).sum())); w = w / w.sum()
rng = np.random.RandomState(args.seed)
for it in range(S3):
    sel = tr_idx[rng.choice(len(tr_idx), 3 * bs, p=w)]
    x = nrm(load(sel, True))
    with torch.no_grad():
        P = torch.cat([E_pad[j](x) for j in range(K)], 1)
    loss = F.cross_entropy(F_md(P), torch.from_numpy(split.label[sel]).long().to(dev))
    opt3.zero_grad(); loss.backward(); opt3.step()
F_md.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 128):
        sel = split.score_idx[i:i + 128]
        x = nrm(load(sel, False))
        scores[sel] = torch.softmax(F_md(torch.cat([E_pad[j](x) for j in range(K)], 1)), 1)[:, 1].cpu().numpy()
fb.finish("DR-MD-Net", args, split, scores, t0, {"s1": S1, "s2": S2, "s3": S3})
