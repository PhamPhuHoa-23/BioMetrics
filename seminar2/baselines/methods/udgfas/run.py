"""UDG-FAS (Liu et al., ICCV 2023, "Towards Unsupervised Domain Generalization for Face Anti-Spoofing") and the SimSiam baseline it builds on, on the leave-one-dataset-out protocol.
NO CODE IS PUBLIC (none listed with the paper): this is OUR RE-IMPLEMENTATION OF THE CORE FROM THE PAPER (Sec. 3, Eqs. 1-5, Sec. 4.1 "Implementation Details"). Say so in the report ("tự cài lại theo bài báo").
Protocol = the paper's UDG-Protocol-1 with 100% labels: (1) UNSUPERVISED pre-training on the faces of the three source datasets (labels never used, only the dataset id for the domain support sets), (2) fine-tuning a ResNet-18 + linear classifier on the labelled source faces.
From the paper: ResNet-18 encoder, SimSiam projector (3 MLP layers) and predictor (2 MLP layers), SGD lr 0.03 + cosine decay, Split-Rotation-Merge with m = 2 (2x2 patches, random rotation, merge n = 2 patch embeddings by averaging, C(4,2) = 6 merged
embeddings), L_SRM (Eq. 1) with the global embedding of the other view as target, in-domain nearest-neighbour positives (Eqs. 2-3), cross-domain nearest-neighbour positives found after domain-specific normalisation (zero mean / unit variance per domain) on the
global feature plus the averaged local feature (distances summed, Eq. 4), total L = L_SRM + lambda1 L_IDNN + lambda2 L_CDNN with lambda1 = 0 before T1 = 30% and lambda2 = 0 before T2 = 60% of the pre-training (their 30 / 60 of 100 epochs), k = 1 neighbour, fine-tune SGD lr 0.001.
NOT STATED and chosen by us: pre-training length (steps instead of 100 epochs: default 6000, batch 64), fine-tuning steps (1500, class-balanced batches of 32), augmentations (flip, small scale/shift, colour jitter, random grayscale), projector/predictor widths (2048/512),
support sets refreshed every 200 steps from un-augmented faces, rotations restricted to multiples of 90 degrees, queries for the neighbour search = current un-augmented face, the NN target is the projector output of the neighbour, pre-training starts from random weights, fine-tune starts from the pre-trained encoder.
--mode simsiam = plain SimSiam on global views (no SRM, no neighbours) followed by the same fine-tuning: the "SimSiam" row of the paper's tables. Score = softmax[:, 1] of the fine-tuned classifier. Final step used, no target-based selection.
"""
import itertools, math, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("UDG-FAS", steps=6000, batch=64)
ap.add_argument("--mode", choices=["udgfas", "simsiam"], default="udgfas")
ap.add_argument("--ft-steps", type=int, default=1500)
ap.add_argument("--refresh", type=int, default=200)
args = ap.parse_args()
dev = args.device
amp = dev.startswith("cuda")
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke)
tr_idx = np.concatenate([split.groups[g] for g in sorted(split.groups)])
dom_of = np.zeros(split.n, np.int64)
for (di, c), g in split.groups.items():
    dom_of[g] = di
steps = 4 if args.smoke else args.steps
B = 8 if args.smoke else args.batch
ft_steps = 2 if args.smoke else args.ft_steps
T1, T2 = int(0.3 * steps), int(0.6 * steps)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def load(idx):
    return torch.from_numpy(np.ascontiguousarray(split.x[idx])).to(dev).permute(0, 3, 1, 2).float() / 255.0


def augment(x):
    b = x.shape[0]
    x = torch.where((torch.rand(b, device=dev) < 0.5).view(-1, 1, 1, 1), x.flip(-1), x)
    s = 1 - 0.3 * torch.rand(b, device=dev)                                   # zoom in up to 30%: mild, so spoof cues are not destroyed
    th = torch.zeros(b, 2, 3, device=dev); th[:, 0, 0] = s; th[:, 1, 1] = s; th[:, :, 2] = (1 - s).unsqueeze(1) * (torch.rand(b, 2, device=dev) * 2 - 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    br = 1 + 0.8 * 0.4 * (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1); ct = 1 + 0.8 * 0.4 * (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1)
    m = x.mean((1, 2, 3), keepdim=True); x = ((x - m) * ct + m) * br
    gray = x.mean(1, keepdim=True).expand_as(x)
    x = torch.where((torch.rand(b, device=dev) < 0.2).view(-1, 1, 1, 1), gray, x)
    return x.clamp(0, 1)


def norm(x):
    return (x - MEAN) / STD


def encoder():
    r = torchvision.models.resnet18()
    r.fc = nn.Identity()
    return r


def mlp(i, h, o, n):
    L = []
    for k in range(n - 1):
        L += [nn.Linear(i if k == 0 else h, h, bias=False), nn.BatchNorm1d(h), nn.ReLU(True)]
    L += [nn.Linear(h if n > 1 else i, o), ] + ([nn.BatchNorm1d(o, affine=False)] if n == 3 else [])
    return nn.Sequential(*L)


f = encoder().to(dev)
g = mlp(512, 2048, 2048, 3).to(dev)
q = nn.Sequential(nn.Linear(2048, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(True), nn.Linear(512, 2048)).to(dev)
opt = torch.optim.SGD(itertools.chain(f.parameters(), g.parameters(), q.parameters()), lr=0.03, momentum=0.9, weight_decay=5e-4)
scaler = torch.cuda.amp.GradScaler(enabled=amp)
COMBOS = list(itertools.combinations(range(4), 2))          # C(4,2) = 6 merged embeddings


def D(p, z):
    return -(F.normalize(p, dim=1) * F.normalize(z.detach(), dim=1)).sum(1).mean()


def local_embeddings(x, rotate):
    """Split into 2x2 patches (+ optional random rotation), encode each: returns [B,4,512]."""
    h = x.shape[-1] // 2
    ps = [x[:, :, i * h:(i + 1) * h, j * h:(j + 1) * h] for i in range(2) for j in range(2)]
    if rotate:
        ps = [torch.rot90(p, int(np.random.randint(4)), (2, 3)) for p in ps]
    e = f(norm(torch.cat(ps))).view(4, x.shape[0], 512).transpose(0, 1)
    return e


@torch.no_grad()
def build_support(idx):
    f.eval(); g.eval()
    H, V, Z = [], [], []
    for i in range(0, len(idx), 128):
        x = load(idx[i:i + 128])
        with torch.autocast("cuda", enabled=amp):
            h = f(norm(x)); v = local_embeddings(x, False).mean(1); z = g(h)
        H.append(h.float()); V.append(v.float()); Z.append(z.float())
    f.train(); g.train()
    return torch.cat(H), torch.cat(V), torch.cat(Z)


def dsn(a, dom):
    out = torch.empty_like(a)
    for d in range(3):
        m = torch.from_numpy(dom == d).to(dev)
        if m.any():
            out[m] = (a[m] - a[m].mean(0)) / (a[m].std(0) + 1e-5)
    return out


t0 = time.time()
rng = np.random.RandomState(args.seed)
sup = None
f.train(); g.train(); q.train()
for it in range(steps):
    for gp in opt.param_groups:
        gp["lr"] = 0.03 * 0.5 * (1 + math.cos(math.pi * it / steps))
    if args.mode == "udgfas" and (it % args.refresh == 0 or sup is None):
        sup = build_support(tr_idx); sup_dom = dom_of[tr_idx]
        sup_hn, sup_vn = dsn(sup[0], sup_dom), dsn(sup[1], sup_dom)
    sel = rng.choice(len(tr_idx), B, replace=False if len(tr_idx) >= B else True)
    idx = tr_idx[sel]; x = load(idx)
    x1, x2 = augment(x), augment(x)
    with torch.autocast("cuda", enabled=amp):
        if args.mode == "simsiam":
            z1, z2 = g(f(norm(x1))), g(f(norm(x2)))
            loss = 0.5 * (D(q(z1), z2) + D(q(z2), z1))
        else:
            z1, z2 = g(f(norm(x1))), g(f(norm(x2)))
            e1, e2 = local_embeddings(x1, True), local_embeddings(x2, True)
            p1 = [q(g(e1[:, list(c)].mean(1))) for c in COMBOS]
            p2 = [q(g(e2[:, list(c)].mean(1))) for c in COMBOS]
            l_srm = sum(0.5 * D(a, z2) + 0.5 * D(b, z1) for a, b in zip(p1, p2)) / len(COMBOS)
            loss = l_srm
            lam1, lam2 = float(it >= T1), float(it >= T2)
            if lam1 or lam2:
                with torch.no_grad():
                    hq = f(norm(x)).float(); vq = local_embeddings(x, False).mean(1).float()
                    own = torch.from_numpy(dom_of[idx]).to(dev)
                    sup_own = torch.from_numpy(sup_dom).to(dev)
                    # in-domain NN (excluding the query itself)
                    d_in = torch.cdist(hq, sup[0]); d_in[sup_own.unsqueeze(0) != own.unsqueeze(1)] = 1e9
                    d_in[d_in < 1e-6] = 1e9
                    z_in = sup[2][d_in.argmin(1)]
                    # cross-domain NN after domain-specific normalisation (global + averaged local distances)
                    qh = torch.empty_like(hq); qv = torch.empty_like(vq)
                    for d in range(3):
                        m = own == d
                        if m.any():
                            qh[m] = (hq[m] - sup[0][sup_own == d].mean(0)) / (sup[0][sup_own == d].std(0) + 1e-5)
                            qv[m] = (vq[m] - sup[1][sup_own == d].mean(0)) / (sup[1][sup_own == d].std(0) + 1e-5)
                    d_cr = torch.cdist(qh, sup_hn) + torch.cdist(qv, sup_vn)
                    d_cr[sup_own.unsqueeze(0) == own.unsqueeze(1)] = 1e9
                    z_cr = sup[2][d_cr.argmin(1)]
                l_in = sum(0.5 * D(a, z_in) + 0.5 * D(b, z_in) for a, b in zip(p1, p2)) / len(COMBOS)
                l_cr = sum(0.5 * D(a, z_cr) + 0.5 * D(b, z_cr) for a, b in zip(p1, p2)) / len(COMBOS)
                loss = loss + lam1 * l_in + lam2 * l_cr
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    if it % 100 == 0:
        print(f"pretrain it {it}/{steps} loss {loss.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)

# fine-tuning on the labelled source faces (ResNet-18 + linear head), lr 0.001 as in the paper
clf = nn.Linear(512, 2).to(dev)
opt2 = torch.optim.SGD(itertools.chain(f.parameters(), clf.parameters()), lr=0.001, momentum=0.9, weight_decay=5e-4)
lab_tr = split.label[tr_idx]
w = np.where(lab_tr == 1, 1.0 / max(1, (lab_tr == 1).sum()), 1.0 / max(1, (lab_tr == 0).sum())); w = w / w.sum()
f.train()
for it in range(ft_steps):
    sel = tr_idx[rng.choice(len(tr_idx), 8 if args.smoke else 32, p=w)]
    x = augment(load(sel)); y = torch.from_numpy(split.label[sel]).long().to(dev)
    with torch.autocast("cuda", enabled=amp):
        loss = F.cross_entropy(clf(f(norm(x))), y)
    opt2.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt2); scaler.update()
    if it % 100 == 0:
        print(f"finetune it {it}/{ft_steps} loss {loss.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
f.eval(); clf.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 128):
        sel = split.score_idx[i:i + 128]
        with torch.autocast("cuda", enabled=amp):
            scores[sel] = torch.softmax(clf(f(norm(load(sel)))).float(), 1)[:, 1].cpu().numpy()
fb.finish("UDG-FAS" if args.mode == "udgfas" else "SimSiam", args, split, scores, t0, {"steps": steps, "ft_steps": ft_steps, "mode": args.mode})
