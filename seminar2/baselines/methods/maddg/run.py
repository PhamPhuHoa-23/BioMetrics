"""MADDG (Shao et al., CVPR 2019, "Multi-adversarial discriminative deep domain generalization for face presentation attack detection") on the leave-one-dataset-out protocol.
Networks (FeatExtractor/DepthEstmator/FeatEmbedder/Discriminator1-3), losses (depth MSE, LSGAN, dual-force hard triplet, BCE) and hyper-parameters are the code of
rshaojimmy/MADDoG @ df11fc7 (the authors' later re-release of MADDG). Their main.py/core/train.py are hard-wired to DataParallel/.cuda()/file lists, so the two stages are re-run here
with the SAME updates: (1) per source domain, pre-train extractor + depth estimator on the depth loss; (2) train with the three domain discriminators (each fed the frozen per-domain
extractor as its "real" features), cross-/intra-domain triplet (W_intra 0.1), classifier BCE (W_cls 1), generator weight 1/3, Adam lr 1e-4 (depth) / 1e-5 (others), betas (0.9, 0.999).
Input = RGB + HSV (6 channels, [0,1]) at 256x256, depth label 32x32 (zero for attacks). Score = sigmoid(classifier logit). Patched: undefined `nettype` global, deprecated addmm_ call, cuda-only GANLoss tensor, BatchNorm init (uniform(1, 0.02) -> normal(1, 0.02)).
Pseudo-depth from make_depth.py (dense 3D face fit with 3DDFA-V2, not PRNet): state this deviation. The authors' schedule is 10 epochs of the largest (domain,class) loader; here steps are fixed (pre 300, main 2000, 10 images per (domain,class)).
"""
import itertools, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("MADDG", steps=2000, batch=10)
ap.add_argument("--pre-steps", type=int, default=300)
args = ap.parse_args()
if not args.depth:
    sys.exit("--depth depth.npz (python make_depth.py ...) is required")
repo = fb.find_repo("MADDoG", args.repo)
sys.path.insert(0, str(repo))
import models.DGFANet as DGFANet
DGFANet.nettype = "ResNet"                                              # referenced but never defined in the release
import models
from models import loss as maddg_loss


def init_weights(m, _kind="xavier"):
    # their weights_init_xavier calls init.uniform(w, 1.0, 0.02) for BatchNorm2d (upper < lower: errors in current PyTorch); the intended pix2pix-style normal(1, 0.02) is used
    def f(l):
        n = l.__class__.__name__
        if "Conv" in n:
            nn.init.xavier_normal_(l.weight.data, gain=1)
        elif "Linear" in n:
            nn.init.xavier_normal_(l.weight.data, gain=1); nn.init.constant_(l.bias.data, 0.0)
        elif "BatchNorm2d" in n:
            nn.init.normal_(l.weight.data, 1.0, 0.02); nn.init.constant_(l.bias.data, 0.0)
    m.apply(f)



def euclidean_dist(x, y):                                               # their version calls the removed addmm_(1, -2, ...) signature
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    return (xx + yy).addmm(x, y.t(), beta=1, alpha=-2).clamp(min=1e-12).sqrt()


maddg_loss.euclidean_dist = euclidean_dist
dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke, depth=args.depth)
steps = 3 if args.smoke else args.steps
pre_steps = 2 if args.smoke else args.pre_steps
bs = 2 if args.smoke else args.batch
if args.smoke:
    for g in split.groups:
        split.groups[g] = split.groups[g][:max(bs, 2)]; split._perm[g] = split.groups[g].copy()


def hsv(x_uint8):
    return np.stack([np.asarray(Image.fromarray(a).convert("HSV")) for a in x_uint8])


def make_input(idx):
    rgb = split.x[idx]
    t = torch.from_numpy(np.ascontiguousarray(np.concatenate([rgb, hsv(rgb)], axis=-1))).to(dev).permute(0, 3, 1, 2).float() / 255.0
    return t


def depth_label(idx):
    d = torch.from_numpy(split.depth[idx]).to(dev).float() / 255.0
    return (d * torch.from_numpy(split.label[idx]).to(dev).float().view(-1, 1, 1)).unsqueeze(1)


def new(name, **kw):
    m = models.create(name, **kw).to(dev)
    init_weights(m, "xavier")
    return m


def domain_batch():
    """bs images per (domain,class): lists of indices and domain ids, domain-major, so rows [2*bs*d : 2*bs*(d+1)] belong to domain d (their layout)."""
    idx, lab = [], []
    for di in range(3):
        for c in (1, 0):
            g = split.draw((di, c), bs); idx.append(g); lab += [c] * bs
    return np.concatenate(idx), torch.tensor(lab, dtype=torch.long, device=dev)


t0 = time.time()
# stage 1: per-domain pre-training of extractor + depth estimator (depth loss only)
pre = []
mse = nn.MSELoss()
for di in range(3):
    fe, de = new("FeatExtractor"), new("DepthEstmator")
    opt = torch.optim.Adam(itertools.chain(fe.parameters(), de.parameters()), lr=1e-4, betas=(0.9, 0.999))
    fe.train(); de.train()
    for it in range(pre_steps):
        g = np.concatenate([split.draw((di, c), bs) for c in (1, 0)])
        ll = mse(de(fe(make_input(g))[0]), depth_label(g))
        opt.zero_grad(); ll.backward(); opt.step()
    fe.eval()
    for p in fe.parameters():
        p.requires_grad_(False)
    pre.append(fe)
    print(f"pre-train domain {di}: depth loss {ll.item():.4f} min {(time.time()-t0)/60:.1f}", flush=True)

# stage 2
FeatExt, DepthEst, FeatEmbd = new("FeatExtractor"), new("DepthEstmator"), new("FeatEmbedder", embed_size=128)
Dis = [new(f"Discriminator{i}") for i in (1, 2, 3)]
crit_adv = maddg_loss.GANLoss(tensor=torch.cuda.FloatTensor if dev.startswith("cuda") else torch.FloatTensor)
crit_cls = nn.BCEWithLogitsLoss()
opt_depth = torch.optim.Adam(itertools.chain(FeatExt.parameters(), DepthEst.parameters()), lr=1e-4, betas=(0.9, 0.999))
opt_conf = torch.optim.Adam(itertools.chain(FeatExt.parameters(), FeatEmbd.parameters()), lr=1e-5, betas=(0.9, 0.999))
opt_crit = [torch.optim.Adam(d.parameters(), lr=1e-5, betas=(0.9, 0.999)) for d in Dis]
tri_inter, tri_intra = maddg_loss.TripletLoss(margin=0.5), maddg_loss.TripletLoss(margin=0.1)
W_trip, W_depth, W_gen, W_intra, W_cls, W_genave = 1, 1, 1, 0.1, 1, 1 / 3


def triplet(feat, lab):
    f = [feat[2 * bs * d:2 * bs * (d + 1)] for d in range(3)]
    l = [lab[2 * bs * d:2 * bs * (d + 1)] for d in range(3)]
    inter = sum(tri_inter(torch.cat([f[a], f[b]], 0), torch.cat([l[a], l[b]], 0))[0] for a, b in ((0, 1), (1, 2), (0, 2)))
    intra = sum(tri_intra(f[d], l[d])[0] for d in range(3))
    return inter + W_intra * intra


for m in [FeatExt, DepthEst, FeatEmbd, *Dis]:
    m.train()
for it in range(steps):
    idx, lab = domain_batch()
    x = make_input(idx)
    with torch.no_grad():
        pre_feat = [pre[d](x[2 * bs * d:2 * bs * (d + 1)])[1] for d in range(3)]
    opt_depth.zero_grad()
    feat_all, _ = FeatExt(x)
    l_depth = W_depth * mse(DepthEst(feat_all), depth_label(idx))
    l_depth.backward(); opt_depth.step()
    opt_conf.zero_grad()
    _, feat = FeatExt(x)
    l_gen = sum(crit_adv(D(feat), True) for D in Dis)
    emb, pred = FeatEmbd(feat)
    l_trip = triplet(emb, lab)
    l_cls = crit_cls(pred.view(-1), lab.float())
    l_g = W_trip * l_trip + W_cls * l_cls + W_gen * W_genave * l_gen
    l_g.backward(); opt_conf.step()
    for d in range(3):
        src = torch.cat([pre_feat[d]] * 3, 0)
        opt_crit[d].zero_grad()
        lc = 0.5 * (crit_adv(Dis[d](src), True) + crit_adv(Dis[d](feat.detach()), False))
        lc.backward(); opt_crit[d].step()
    if it % 100 == 0:
        print(f"it {it}/{steps} depth {l_depth.item():.4f} trip {l_trip.item():.3f} cls {l_cls.item():.3f} gen {l_gen.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
FeatExt.eval(); FeatEmbd.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 64):
        sel = split.score_idx[i:i + 64]
        scores[sel] = torch.sigmoid(FeatEmbd(FeatExt(make_input(sel))[1])[1]).view(-1).cpu().numpy()
fb.finish("MADDG", args, split, scores, t0, {"steps": steps, "pre_steps": pre_steps})
