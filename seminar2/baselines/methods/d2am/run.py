"""D2AM (Chen et al., AAAI 2021, "Generalizable Representation Learning for Mixture Domain Face Anti-Spoofing") on the leave-one-dataset-out protocol.
NO CODE IS PUBLIC: this is OUR RE-IMPLEMENTATION OF THE CORE FROM THE PAPER (arXiv 2105.02453), not the authors' code. Say so in the report ("tự cài lại theo bài báo").
From the paper: pseudo-domain labels by K-means (K = 3) on per-channel mean/std "domain features" (ImageNet ResNet-18 features in the first round, the current extractor afterwards), live and attack faces
clustered separately and matched with the Hungarian algorithm, re-done periodically (domain dynamic adjustment); meta-learning over the 3 pseudo-domains (2 meta-train, 1 meta-test), inner step alpha = 1e-3 on the
meta-learner only, MMD loss (weight 0.05) between the meta-learner's adaptation layer (pooled feature before the output layer) and samples from N(0, I), BCE classification, 32x32 depth regression (PRNet depth in the paper),
Adam, outer lr 1e-4, input RGB+HSV 6 channels at 256x256. Extractor / meta-learner / depth estimator are the released RFM networks (the paper does not give its backbone; same lineage).
LEFT OUT (state it): the discriminative-channel selection and the domain-enhancement entropy loss L_p of the DRLM modules (the paper's own ablation: about +1 point HTER), so this is "D2AM without DRLM".
NOT STATED and chosen by us: batch (10 live + 10 attack per pseudo-domain), steps (2000), re-clustering every 400 steps, multi-scale RBF kernel for the MMD, domain features from the 4 stages, sigmoid output as score. Depth: make_depth.py (3DDFA-V2).
"""
import itertools, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("D2AM", steps=2000, batch=10)
ap.add_argument("--recluster", type=int, default=400)
args = ap.parse_args()
if not args.depth:
    sys.exit("--depth depth.npz (python make_depth.py ...) is required")
if not args.weights:
    sys.exit("--weights resnet18-*.pth is required (first-round domain features)")
repo = fb.find_repo("AAAI2020-RFMetaFAS", args.repo)
sys.path.insert(0, str(repo))
import models, torchvision
dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke, depth=args.depth)
tr_idx = np.concatenate([split.groups[g] for g in sorted(split.groups)])
steps = 3 if args.smoke else args.steps
bs = 2 if args.smoke else args.batch
K, ALPHA, LAM_M = 3, 1e-3, 0.05


def init_weights(m):
    def f(l):
        n = l.__class__.__name__
        if "Conv" in n:
            nn.init.xavier_normal_(l.weight.data, gain=1)
        elif "Linear" in n:
            nn.init.xavier_normal_(l.weight.data, gain=1); nn.init.constant_(l.bias.data, 0.0)
        elif "BatchNorm2d" in n:
            nn.init.normal_(l.weight.data, 1.0, 0.02); nn.init.constant_(l.bias.data, 0.0)
    m.apply(f)


E, Dp, M = models.create("FeatExtractor").to(dev), models.create("DepthEstmator").to(dev), models.create("FeatEmbedder", momentum=0.1).to(dev)
for m in (E, Dp, M):
    init_weights(m); m.train()
opt = torch.optim.Adam(itertools.chain(E.parameters(), Dp.parameters(), M.parameters()), lr=1e-4, betas=(0.9, 0.999))
bce, mse = nn.BCEWithLogitsLoss(), nn.MSELoss()
r18 = torchvision.models.resnet18(); r18.load_state_dict(torch.load(args.weights, map_location="cpu")); r18 = r18.to(dev).eval()


def six(idx):
    rgb = split.x[idx]
    hsv = np.stack([np.asarray(Image.fromarray(a).convert("HSV")) for a in rgb])
    return torch.from_numpy(np.ascontiguousarray(np.concatenate([rgb, hsv], axis=-1))).to(dev).permute(0, 3, 1, 2).float() / 255.0


def dlab(idx):
    d = torch.from_numpy(split.depth[idx]).to(dev).float() / 255.0
    return (d * torch.from_numpy(split.label[idx]).to(dev).float().view(-1, 1, 1)).unsqueeze(1)


def stats(fs):
    return torch.cat([torch.cat([f.mean((2, 3)), f.std((2, 3))], 1) for f in fs], 1)


@torch.no_grad()
def domain_features(idx, use_r18):
    out = []
    for i in range(0, len(idx), 128):
        sel = idx[i:i + 128]
        if use_r18:
            x = torch.from_numpy(np.ascontiguousarray(split.x[sel])).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = (x - torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
            h = r18.maxpool(r18.relu(r18.bn1(r18.conv1(x)))); f1 = r18.layer1(h); f2 = r18.layer2(f1); f3 = r18.layer3(f2); f4 = r18.layer4(f3)
            out.append(stats([f1, f2, f3, f4]).cpu())
        else:
            x = six(sel); dx1 = E.inc(x); dx2 = E.down1(dx1); dx3 = E.down2(dx2); dx4 = E.down3(dx3)
            out.append(stats([dx1, dx2, dx3, dx4]).cpu())
    return torch.cat(out).numpy()


def recluster(first):
    """K-means (K=3) on domain features, live and attack separately, matched with the Hungarian algorithm (Sec. 3.1 of the paper)."""
    was = (E.training,); E.eval()
    lab = {}
    cents = {}
    for c in (1, 0):
        ids = tr_idx[split.label[tr_idx] == c]
        feats = domain_features(ids, first)
        mu, sd = feats.mean(0), feats.std(0) + 1e-6
        z = (feats - mu) / sd
        sub = np.random.RandomState(0).choice(len(z), min(3000, len(z)), replace=False)
        km = KMeans(n_clusters=K, n_init=3, random_state=0).fit(z[sub])
        lab[c] = (ids, km.predict(z)); cents[c] = (km.cluster_centers_, mu, sd)
    # match attack clusters to live clusters (same feature space only if standardised alike: use the live statistics for both)
    zl = cents[1][0]
    fa = domain_features(lab[0][0], first); za = (fa - cents[1][1]) / cents[1][2]
    kma = KMeans(n_clusters=K, n_init=3, random_state=0).fit(za[np.random.RandomState(0).choice(len(za), min(3000, len(za)), replace=False)])
    la = kma.predict(za)
    cost = ((zl[:, None, :] - kma.cluster_centers_[None, :, :]) ** 2).sum(-1)
    r, cidx = linear_sum_assignment(cost)
    remap = np.zeros(K, int); remap[cidx] = r
    groups = {}
    for k in range(K):
        groups[k, 1] = lab[1][0][lab[1][1] == k]
        groups[k, 0] = lab[0][0][remap[la] == k]
    E.train()
    return groups


def mmd(h):
    p = torch.randn_like(h)
    xx = torch.cat([h, p]); sq = (xx * xx).sum(1, keepdim=True); d2 = (sq + sq.t() - 2 * xx @ xx.t()).clamp_min(0) / h.shape[1]      # no cdist: it has no double backward
    kmat = sum(torch.exp(-d2 / (2 * s * s)) for s in (0.5, 1.0, 2.0))
    n = len(h)
    return kmat[:n, :n].mean() + kmat[n:, n:].mean() - 2 * kmat[:n, n:].mean()


def m_forward(params, feat):
    """meta-learner with (adapted) weights: returns logit and the pooled adaptation-layer feature."""
    fp = {k[len("features."):]: v for k, v in params.items() if k.startswith("features.")}
    h = torch.func.functional_call(M.features, fp, (feat,)).flatten(1)
    return F.linear(h, params["fc.weight"], params["fc.bias"]).view(-1), h


t0 = time.time()
groups = recluster(True)
print("pseudo-domain sizes (live/attack):", {k: len(v) for k, v in groups.items()}, flush=True)
if args.smoke:
    groups = {k: v[:max(bs, 2)] if len(v) else split.groups[(0, k[1])][:2] for k, v in groups.items()}
rng = np.random.RandomState(args.seed)
for it in range(steps):
    if it > 0 and it % args.recluster == 0 and not args.smoke:
        groups = recluster(False)
    doms = []
    for k in range(K):
        g = np.concatenate([rng.choice(groups[k, 1], bs), rng.choice(groups[k, 0], bs)])
        doms.append((six(g), torch.from_numpy(split.label[g]).float().to(dev), dlab(g)))
    order = list(range(K)); rng.shuffle(order); tr_d, te_d = order[:2], order[2]
    params = dict(M.named_parameters()); buffers = dict(M.named_buffers())
    full = {**params, **buffers}
    l_tr = 0; adapted = []
    for d in tr_d:
        x, y, dg = doms[d]
        fa, f4 = E(x)
        logit, h = m_forward(full, f4)
        l = bce(logit, y) + LAM_M * mmd(h)
        l_tr = l_tr + l + mse(Dp(fa), dg)
        g = torch.autograd.grad(bce(logit, y) + LAM_M * mmd(h), list(params.values()), create_graph=True, retain_graph=True, allow_unused=True)
        adapted.append({**{k: (v - ALPHA * gr if gr is not None else v) for (k, v), gr in zip(params.items(), g)}, **buffers})
    x, y, dg = doms[te_d]
    fa, f4 = E(x)
    l_te = mse(Dp(fa), dg)
    for a in adapted:
        logit, h = m_forward(a, f4)
        l_te = l_te + bce(logit, y) + LAM_M * mmd(h)
    loss = l_tr + l_te
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 100 == 0:
        print(f"it {it}/{steps} loss {loss.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
E.eval(); M.eval()
full = {**dict(M.named_parameters()), **dict(M.named_buffers())}
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 64):
        sel = split.score_idx[i:i + 64]
        scores[sel] = torch.sigmoid(m_forward(full, E(six(sel))[1])[0]).cpu().numpy()
fb.finish("D2AM", args, split, scores, t0, {"steps": steps})
