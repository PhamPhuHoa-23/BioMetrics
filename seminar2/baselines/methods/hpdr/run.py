"""HPDR (Hu et al., CVPR 2024, "Rethinking Generalizable Face Anti-spoofing via Hierarchical Prototype-guided Distribution Refinement in Hyperbolic Space") on the leave-one-dataset-out protocol.
NO CODE IS PUBLIC (project page 404): this is OUR RE-IMPLEMENTATION FROM THE PAPER, written from its Sec. 3-4 and Eqs. (1)-(20). Say so in the report ("tự cài lại theo bài báo").
From the paper: Poincare ball with curvature c = 0.01, exponential map at the origin, hyperbolic distance (Eq. 2); K = 20 leaf prototypes per class (2K = 40) and K' = 256 none-leaf prototypes in 256-d,
evenly assigned to the class's nearest prototypes inside the batch (Eq. 6, capacity ceil(n/K)); L_PI (Eq. 7), L_II = d_H(detach z, z_aug) + || d_H(detach z, P_leaf) - d_H(z_aug, P_leaf) ||_2 (Eqs. 8-10),
L_PP = LCA triplet loss (Eqs. 12-15, k = 3 nearest neighbours, margin delta = 0.1, Gumbel-sampled lowest common ancestors among the none-leaf prototypes) + L_P-Origin (Eq. 16) + L_PP-leaf (Eq. 17),
prototype-oriented classifier sigmoid(W . d_H(z, P_leaf)) with BCE (Eq. 19), total = L_pred + L_PI + L_II + L_PP (Eq. 20). Adam lr 1e-3, betas (0.9, 0.999), 5 images per (domain, class) per step (batch 30), 256x256 RGB.
NOT STATED in the paper and chosen by us: encoder (the released MADDG/DepthNet-style FeatExtractor + 3 conv blocks + GAP + linear to 256-d), the augmentation used for x_aug (flip + colour jitter + small affine), number of sampled
triplets per step (64), a hinge [.]_+ on the triplet brackets (they are printed without it), Gumbel-max over log pi (the paper writes pi + g), steps (2000), final step used (no target-based selection), W has 2K entries.
Score = sigmoid(W . d_H(z, P_leaf)).
"""
import sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("HPDR", steps=2000, batch=5)
ap.add_argument("--triplets", type=int, default=64)
ap.add_argument("--w-ii", type=float, default=1.0, help="weight of L_II (the paper sums the terms; weight chosen on source validation only)")
ap.add_argument("--clip", type=float, default=0.0, help="clip the Euclidean norm of the encoder output to this radius before the exponential map (feature clipping of clipped hyperbolic classifiers); 0 = off")
args = ap.parse_args()
repo = fb.find_repo("MADDoG", args.repo)
sys.path.insert(0, str(repo))
import models.DGFANet as DG
DG.nettype = "ResNet"
dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke)
steps = 3 if args.smoke else args.steps
bs = 2 if args.smoke else args.batch
if args.smoke:
    for g in split.groups:
        split.groups[g] = split.groups[g][:max(bs, 2)]; split._perm[g] = split.groups[g].copy()
C, KP, KN, D, KNN, DELTA = 0.01, 20, 256, 256, 3, 0.1
SC = C ** 0.5


def mobius_add(u, v):                       # u [...,D], v [...,D]  (Eq. 1)
    uv = (u * v).sum(-1, keepdim=True); u2 = (u * u).sum(-1, keepdim=True); v2 = (v * v).sum(-1, keepdim=True)
    return ((1 + 2 * C * uv + C * v2) * u + (1 - C * u2) * v) / (1 + 2 * C * uv + C * C * u2 * v2).clamp_min(1e-9)


def dist(u, v):                              # u [N,D], v [M,D] -> [N,M]  (Eq. 2)
    d = mobius_add(-u.unsqueeze(1), v.unsqueeze(0)).norm(dim=-1)
    return 2 / SC * torch.atanh((SC * d).clamp(max=1 - 1e-5))


def expmap0(v):                              # Eq. 3 at x = 0
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.tanh(SC * n) * v / (SC * n)


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.ext = DG.FeatExtractor(in_channels=3)
        cb = lambda i, o, pool: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), *( [nn.MaxPool2d(2)] if pool else []))
        self.conv = nn.Sequential(cb(128, 128, True), cb(128, 256, True), cb(256, 512, False), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(512, D)

    def forward(self, x):
        return self.fc(self.conv(self.ext(x)[1]))


enc = Enc().to(dev)
leaf_e = nn.Parameter(torch.randn(2 * KP, D, device=dev) * 0.1)       # Euclidean init, mapped by expmap0 (Sec. 3.2); rows 0..K-1 = attack, K..2K-1 = live
non_e = nn.Parameter(torch.randn(KN, D, device=dev) * 0.1)
Wc = nn.Linear(2 * KP, 1).to(dev)
opt = torch.optim.Adam(list(enc.parameters()) + [leaf_e, non_e] + list(Wc.parameters()), lr=1e-3, betas=(0.9, 0.999))
rng = np.random.RandomState(args.seed)


def emb(x):                                  # encoder -> (optional norm clip) -> exponential map at the origin
    v = enc(x)
    if args.clip > 0:
        v = v * (args.clip / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
    return expmap0(v)


def aug(x):                                  # x [B,3,H,W] in [0,1]
    b = x.shape[0]
    x = torch.where((torch.rand(b, device=x.device) < 0.5).view(-1, 1, 1, 1), x.flip(-1), x)
    x = x * (1 + 0.2 * (torch.rand(b, 1, 1, 1, device=x.device) - 0.5)) + 0.1 * (torch.rand(b, 3, 1, 1, device=x.device) - 0.5)
    th = torch.zeros(b, 2, 3, device=x.device); s = 1 + 0.1 * (torch.rand(b, device=x.device) - 0.5)
    th[:, 0, 0] = s; th[:, 1, 1] = s; th[:, :, 2] = 0.1 * (torch.rand(b, 2, device=x.device) - 0.5)
    return F.grid_sample(x.clamp(0, 1), F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False)


def img(idx):
    return torch.from_numpy(np.ascontiguousarray(split.x[idx])).to(dev).permute(0, 3, 1, 2).float() / 255.0


def assign(z, y, Pl):
    """Eq. 6 with the even-load rule: per class, samples go to their nearest prototypes with capacity ceil(n/K)."""
    with torch.no_grad():
        d = dist(z, Pl).cpu().numpy(); asg = np.zeros(len(z), np.int64)
        for c in (0, 1):
            ids = np.where(y == c)[0]
            if len(ids) == 0:
                continue
            cap = int(np.ceil(len(ids) / KP)); cols = np.repeat(np.arange(KP) + c * KP, cap)
            r, cidx = linear_sum_assignment(d[np.ix_(ids, cols)])
            asg[ids[r]] = cols[cidx]
    return torch.from_numpy(asg).to(dev)


def pp_loss(Pl, Pn):
    dll = dist(Pl, Pl); dln = dist(Pl, Pn); dnn = dist(Pn, Pn)
    n = len(Pl)
    eye = torch.eye(n, dtype=torch.bool, device=dev)
    nn_idx = (dll + 1e9 * eye).topk(KNN, largest=False).indices
    N = torch.zeros(n, n, dtype=torch.bool, device=dev); N.scatter_(1, nn_idx, True)
    pos = (N & N.t()) & ~eye                  # Eq. 12: mutual k-nearest neighbours
    pi, pj = pos.nonzero(as_tuple=True)
    neg_mask = ~(N & N.t()) & ~eye
    if len(pi) == 0:
        lca = torch.zeros((), device=dev)
    else:
        t = min(args.triplets, len(pi)); sel = torch.randperm(len(pi), device=dev)[:t]; pi, pj = pi[sel], pj[sel]
        pk = torch.multinomial(neg_mask[pi].float() + 1e-9, 1).squeeze(1)
        g = lambda: -torch.log(-torch.log(torch.rand(t, KN, device=dev).clamp(1e-9, 1 - 1e-9)))
        rho_ij = (-torch.maximum(dln[pi], dln[pj]) + g()).argmax(1)                      # Eqs. 13-14 (Gumbel-max over log pi)
        rho_ijk = (-torch.maximum(dnn[rho_ij], dln[pk]) + g()).argmax(1)                 # LCA of rho_ij and p_k
        a = dln[pi, rho_ij] - dln[pi, rho_ijk] + DELTA
        b = dln[pj, rho_ij] - dln[pj, rho_ijk] + DELTA
        c_ = dln[pk, rho_ijk] - dln[pk, rho_ij] + DELTA
        lca = (F.relu(a) + F.relu(b) + F.relu(c_)).mean()
    org = torch.log1p(torch.exp(-dist(Pl, torch.zeros(1, D, device=dev))).sum())          # Eq. 16
    leaf = torch.log1p(torch.exp(-dll[~eye]).sum())                                       # Eq. 17
    return lca + org + leaf


t0 = time.time()
enc.train()
for it in range(steps):
    idx = np.concatenate([split.draw((di, c), bs) for di in range(3) for c in (1, 0)])
    y = torch.from_numpy(split.label[idx]).long().to(dev); x = img(idx)
    z = emb(x); za = emb(aug(x))
    Pl, Pn = expmap0(leaf_e), expmap0(non_e)
    asg = assign(z.detach(), split.label[idx], Pl.detach())
    dz = dist(z, Pl)
    l_pi = F.cross_entropy(-dz, asg)                                                      # Eq. 7
    dza = dist(za, Pl)
    l_ii = dist(z.detach(), za).diagonal().mean() + (dist(z.detach(), Pl) - dza).norm(dim=1).mean()   # Eqs. 8-10
    l_pp = pp_loss(Pl, Pn)
    l_pred = F.binary_cross_entropy_with_logits(Wc(dz).view(-1), y.float())              # Eq. 19
    loss = l_pred + l_pi + args.w_ii * l_ii + l_pp
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 100 == 0:
        print(f"it {it}/{steps} pred {l_pred.item():.3f} PI {l_pi.item():.3f} II {l_ii.item():.3f} PP {l_pp.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
enc.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    Pl = expmap0(leaf_e)
    for i in range(0, len(split.score_idx), 64):
        sel = split.score_idx[i:i + 64]
        scores[sel] = torch.sigmoid(Wc(dist(emb(img(sel)), Pl))).view(-1).cpu().numpy()
fb.finish("HPDR", args, split, scores, t0, {"steps": steps, "w_ii": args.w_ii, "clip": args.clip})
