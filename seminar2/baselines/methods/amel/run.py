"""AMEL (Zhou et al., ACM MM 2022, "Adaptive Mixture of Experts Learning for Generalizable Face Anti-Spoofing") on the leave-one-dataset-out protocol.
NO CODE IS PUBLIC: this is OUR RE-IMPLEMENTATION OF THE CORE FROM THE PAPER (arXiv 2207.09868), not the authors' code. Say so in the report ("tự cài lại theo bài báo").
Taken from the paper: MADDG backbone (we use the released MADDoG FeatExtractor, RGB input) + one Domain-Specific Expert per source domain (K residual 1x1 Conv+BN+ReLU blocks on the shared feature),
Domain-Expert Aggregation (parameter-free masked softmax attention between the GAP common feature and the GAP expert outputs), classifier + depth head on f(x) = F + sum_k w_k * delta_k(F),
episodes: (1) normal step on all domains with each sample's own expert (updates backbone/classifier/depth only), (2) meta-train on 2 domains: one inner step (beta 1e-4) on the experts,
(3) meta-test on the held-out domain with the ADAPTED experts and the AGGREGATED feature: L_cls + L_dep + lambda * ||E_own(x) - F_agg(x)||^2 (lambda 0.1), (4) experts updated with Adam gamma 1e-4 on L_trn + L_val. Adam 1e-4, binary CE + 32x32 depth MSE.
NOT STATED in the paper and chosen by us: batch (10 live + 10 attack per domain), steps (2000), 2 blocks per expert, attention scale 1/sqrt(d) (paper: none), hidden widths, classifier/depth heads (the MADDG-style FeatEmbedder
for the classifier and a 3-conv depth head on the 128x32x32 feature), experts adapted first-order in the backbone (the meta phase uses the detached backbone feature: only expert weights are meta-updated, as in the paper).
Depth: make_depth.py (3DDFA-V2), not PRNet. Score = sigmoid(classifier logit) of the aggregated feature. The final step is used (no target-based selection).
"""
import itertools, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("AMEL", steps=2000, batch=10)
ap.add_argument("--blocks", type=int, default=2)
args = ap.parse_args()
if not args.depth:
    sys.exit("--depth depth.npz (python make_depth.py ...) is required")
repo = fb.find_repo("MADDoG", args.repo)
sys.path.insert(0, str(repo))
import models.DGFANet as DG
DG.nettype = "ResNet"
dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke, depth=args.depth)
steps = 3 if args.smoke else args.steps
bs = 2 if args.smoke else args.batch
if args.smoke:
    for g in split.groups:
        split.groups[g] = split.groups[g][:max(bs, 2)]; split._perm[g] = split.groups[g].copy()
K = 3


class Expert(nn.Module):
    def __init__(self, c=128, blocks=2):
        super().__init__()
        self.b = nn.Sequential(*[nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)) for _ in range(blocks)])

    def forward(self, x):
        return self.b(x)


def mk(m):
    return m.to(dev)


backbone = mk(DG.FeatExtractor(in_channels=3))
cls = mk(DG.FeatEmbedder(embed_size=128))
dep = mk(nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True), nn.Conv2d(32, 1, 3, padding=1)))
experts = nn.ModuleList([Expert(128, args.blocks) for _ in range(K)]).to(dev)
for m in (backbone, cls, dep, experts):
    m.train()
opt_b = torch.optim.Adam(itertools.chain(backbone.parameters(), cls.parameters(), dep.parameters()), lr=1e-4)
opt_e = torch.optim.Adam(experts.parameters(), lr=1e-4)
BETA, LAM = 1e-4, 0.1
bce, mse = nn.BCEWithLogitsLoss(), nn.MSELoss()
names_e = [n for n, _ in experts.named_parameters()]


def make_input(idx):
    return torch.from_numpy(np.ascontiguousarray(split.x[idx])).to(dev).permute(0, 3, 1, 2).float() / 255.0


def dlab(idx):
    d = torch.from_numpy(split.depth[idx]).to(dev).float() / 255.0
    return (d * torch.from_numpy(split.label[idx]).to(dev).float().view(-1, 1, 1)).unsqueeze(1)


def run_expert(k, f, params=None):
    if params is None:
        return experts[k](f)
    return torch.func.functional_call(experts[k], {n[len(f"{k}."):]: p for n, p in params.items() if n.startswith(f"{k}.")}, (f,))


def aggregate(f, params=None):
    """f + sum_k w_k * delta_k(f), w = softmax_k <GAP f, GAP delta_k> (parameter-free attention)."""
    deltas = [run_expert(k, f, params) for k in range(K)]
    q = f.mean((2, 3))
    s = torch.stack([(q * d.mean((2, 3))).sum(1) for d in deltas], 1) / (q.shape[1] ** 0.5)
    w = torch.softmax(s, 1)
    return f + sum(w[:, k].view(-1, 1, 1, 1) * deltas[k] for k in range(K)), deltas


def heads(f, y, dgt):
    logit = cls(f)[1].view(-1)
    return bce(logit, y) + mse(dep(f), dgt)


t0 = time.time()
for it in range(steps):
    parts = []
    for di in range(K):
        g = np.concatenate([split.draw((di, c), bs) for c in (1, 0)])
        parts.append(g)
    idx = np.concatenate(parts)
    x = make_input(idx); y = torch.from_numpy(split.label[idx]).float().to(dev); dg = dlab(idx)
    n_d = len(idx) // K
    # (1) normal step: own expert (expert weights fixed), updates backbone / classifier / depth head
    Fm = backbone(x)[1]
    f_own = torch.cat([Fm[d * n_d:(d + 1) * n_d] + torch.func.functional_call(experts[d], {n: p.detach() for n, p in experts[d].named_parameters()}, (Fm[d * n_d:(d + 1) * n_d],)) for d in range(K)], 0)
    loss_b = heads(f_own, y, dg)
    opt_b.zero_grad(); loss_b.backward(); opt_b.step()
    # (2)+(3) meta phase on the (detached) backbone feature: only expert weights are meta-updated
    Fd = Fm.detach()
    val = np.random.randint(K); trn = [d for d in range(K) if d != val]
    cls.requires_grad_(False); dep.requires_grad_(False)
    params = {n: p for n, p in experts.named_parameters()}
    l_trn = 0
    for d in trn:
        sl = slice(d * n_d, (d + 1) * n_d)
        l_trn = l_trn + heads(Fd[sl] + run_expert(d, Fd[sl]), y[sl], dg[sl])
    grads = torch.autograd.grad(l_trn, list(params.values()), create_graph=True, allow_unused=True)
    adapted = {n: (p - BETA * g if g is not None else p) for (n, p), g in zip(params.items(), grads)}
    sl = slice(val * n_d, (val + 1) * n_d)
    f_agg, _ = aggregate(Fd[sl], adapted)
    e_own = run_expert(val, Fd[sl], adapted)
    l_val = heads(f_agg, y[sl], dg[sl]) + LAM * (e_own - f_agg).pow(2).mean()          # E_own: the held-out domain's own expert (adapted weights)
    opt_e.zero_grad(); (l_trn + l_val).backward(); opt_e.step()
    cls.requires_grad_(True); dep.requires_grad_(True)
    if it % 100 == 0:
        print(f"it {it}/{steps} normal {loss_b.item():.3f} trn {float(l_trn):.3f} val {l_val.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
for m in (backbone, cls, dep, experts):
    m.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 64):
        sel = split.score_idx[i:i + 64]
        Fm = backbone(make_input(sel))[1]
        scores[sel] = torch.sigmoid(cls(aggregate(Fm)[0])[1]).view(-1).cpu().numpy()
fb.finish("AMEL", args, split, scores, t0, {"steps": steps})
