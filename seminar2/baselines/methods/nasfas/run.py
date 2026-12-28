"""NAS-FAS without the search ("CDC network + domain-aware meta-learning"), on the leave-one-dataset-out protocol.
NO CODE IS PUBLIC for NAS-FAS (Yu et al., TPAMI 2021, arXiv 2011.02062) and the searched cell structures are only drawn in figures that the text does not describe, so the SEARCHED network CANNOT be reproduced.
What this file does instead, and the report MUST say so (e.g. row name "NAS-FAS (no architecture search)"): the paper's own backbone template CDN_CDC (Table 1: the central-difference-convolution depth network = the released CDCN from
ZitongYu/CDCN @ fd8370e, theta = 0.7, 32x32 depth head) trained with the paper's multi-domain scheme D-Meta (first-order, Eq. 13: N-1 support domains take one inner step with gamma1 = 1e-4, the query domain's loss at the adapted weights
gives the gradient applied to the shared weights), loss = MSE + contrastive depth loss, Adam lr 1e-4, weight decay 5e-5, batch 8 per domain, depth label 32x32 (zero for attacks), score = mean of the predicted depth map.
NOT DONE: neural architecture search, the static-dynamic (rank-pooled) input (only single frames exist here; static image only), the 1300-epoch schedule (steps: default 2000). Depth: make_depth.py (3DDFA-V2), not PRNet.
"""
import copy, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("NAS-FAS (no search)", steps=2000, batch=8)
args = ap.parse_args()
if not args.depth:
    sys.exit("--depth depth.npz (python make_depth.py ...) is required")
repo = fb.find_repo("CDCN", args.repo)
sys.path.insert(0, str(repo / "CVPR2020_paper_codes"))
from models.CDCNs import Conv2d_cd, CDCN

dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke, depth=args.depth)
steps = 2 if args.smoke else args.steps
bs = 2 if args.smoke else args.batch
if args.smoke:
    for g in split.groups:
        split.groups[g] = split.groups[g][:max(bs, 2)]; split._perm[g] = split.groups[g].copy()
KER = torch.tensor([[[1, 0, 0], [0, -1, 0], [0, 0, 0]], [[0, 1, 0], [0, -1, 0], [0, 0, 0]], [[0, 0, 1], [0, -1, 0], [0, 0, 0]],
                    [[0, 0, 0], [1, -1, 0], [0, 0, 0]], [[0, 0, 0], [0, -1, 1], [0, 0, 0]],
                    [[0, 0, 0], [0, -1, 0], [1, 0, 0]], [[0, 0, 0], [0, -1, 0], [0, 1, 0]], [[0, 0, 0], [0, -1, 0], [0, 0, 1]]], dtype=torch.float32).unsqueeze(1).to(dev)


def cd(m):
    return F.conv2d(m.unsqueeze(1).expand(-1, 8, -1, -1), KER, groups=8)


def batch(di):
    idx = np.concatenate([split.draw((di, 1), bs // 2 if bs > 1 else 1), split.draw((di, 0), bs // 2 if bs > 1 else 1)])
    x = (torch.from_numpy(np.ascontiguousarray(split.x[idx])).to(dev).permute(0, 3, 1, 2).float() - 127.5) / 128
    d = torch.from_numpy(split.depth[idx]).to(dev).float() / 255.0 * torch.from_numpy(split.label[idx]).to(dev).float().view(-1, 1, 1)
    flip = torch.rand(len(idx), device=dev) < 0.5
    return torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x), torch.where(flip.view(-1, 1, 1), d.flip(-1), d)


def loss_fn(net, x, d):
    out = net(x)[0]
    return F.mse_loss(out, d) + F.mse_loss(cd(out), cd(d))


net = CDCN(basic_conv=Conv2d_cd, theta=0.7).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=5e-5)
GAMMA1 = 1e-4
rng = np.random.RandomState(args.seed)
t0 = time.time()
net.train()
for it in range(steps):
    order = list(range(3)); rng.shuffle(order); sup, qry = order[:2], order[2]
    opt.zero_grad()
    xq, dq = batch(qry)
    tot = 0.0
    for d_ in sup:
        fast = copy.deepcopy(net)                                  # inner step on a support domain, then the query loss at the adapted weights (first-order D-Meta)
        xs, ds = batch(d_)
        g = torch.autograd.grad(loss_fn(fast, xs, ds), list(fast.parameters()))
        with torch.no_grad():
            for p, gr in zip(fast.parameters(), g):
                p -= GAMMA1 * gr
        lq = loss_fn(fast, xq, dq)
        gq = torch.autograd.grad(lq, list(fast.parameters()))
        for p, gr in zip(net.parameters(), gq):
            p.grad = gr.clone() if p.grad is None else p.grad + gr
        tot += lq.item()
    with torch.no_grad():                                          # BatchNorm statistics were updated on the copy only: carry them back, otherwise eval-mode BN keeps its initial statistics
        for b, bf in zip(net.buffers(), fast.buffers()):
            b.copy_(bf)
    opt.step()
    if it % 100 == 0:
        print(f"it {it}/{steps} query loss {tot/len(sup):.4f} min {(time.time()-t0)/60:.1f}", flush=True)
net.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 32):
        sel = split.score_idx[i:i + 32]
        x = (torch.from_numpy(np.ascontiguousarray(split.x[sel])).to(dev).permute(0, 3, 1, 2).float() - 127.5) / 128
        scores[sel] = net(x)[0].flatten(1).mean(1).cpu().numpy()
fb.finish("NAS-FAS-nosearch", args, split, scores, t0, {"steps": steps})
