"""RFM (Shao et al., AAAI 2020, "Regularized fine-grained meta face anti-spoofing") on the leave-one-dataset-out protocol.
Networks (FeatExtractor / DepthEstmator / FeatEmbedder with the functional forward for the meta update) and the meta-learning step are the code of rshaojimmy/AAAI2020-RFMetaFAS @ 7bf0809.
Their main.py/core/train.py are hard-wired to DataParallel/.cuda()/file lists, so the loop is re-run here with the SAME update: shuffle the 3 source domains, meta-train on 2 (classifier + depth
loss, inner step size 1e-3 on the FeatEmbedder through create_graph gradients), meta-test on the 3rd with the adapted classifier weights, loss = meta-train + W_metatest * meta-test with
W_depth 10, W_metatest 1, Adam lr 1e-3, betas (0.9, 0.999), BN momentum 1 (their default). Input = RGB + HSV (6 channels, [0,1]) at 256x256, depth label 32x32 (zero for attacks).
Score = sigmoid(classifier logit). Pseudo-depth from make_depth.py (dense 3D face fit with 3DDFA-V2, not PRNet): state this deviation. BatchNorm init uniform(1, 0.02) (invalid range) replaced by normal(1, 0.02).
Steps fixed (default 2000, 10 images per (domain,class)) instead of 10 epochs of the largest loader.
"""
import random, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("RFM", steps=2000, batch=10)
args = ap.parse_args()
if not args.depth:
    sys.exit("--depth depth.npz (python make_depth.py ...) is required")
repo = fb.find_repo("AAAI2020-RFMetaFAS", args.repo)
sys.path.insert(0, str(repo))
import models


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


dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke, depth=args.depth)
steps = 3 if args.smoke else args.steps
bs = 2 if args.smoke else args.batch
if args.smoke:
    for g in split.groups:
        split.groups[g] = split.groups[g][:max(bs, 2)]; split._perm[g] = split.groups[g].copy()


def make_input(idx):
    rgb = split.x[idx]
    hsv = np.stack([np.asarray(Image.fromarray(a).convert("HSV")) for a in rgb])
    return torch.from_numpy(np.ascontiguousarray(np.concatenate([rgb, hsv], axis=-1))).to(dev).permute(0, 3, 1, 2).float() / 255.0


def depth_label(idx):
    d = torch.from_numpy(split.depth[idx]).to(dev).float() / 255.0
    return (d * torch.from_numpy(split.label[idx]).to(dev).float().view(-1, 1, 1)).unsqueeze(1)


FeatExt, DepthEst = models.create("FeatExtractor").to(dev), models.create("DepthEstmator").to(dev)
FeatEmbd = models.create("FeatEmbedder", momentum=1).to(dev)
for m in (FeatExt, DepthEst, FeatEmbd):
    init_weights(m); m.train()
import itertools
opt = torch.optim.Adam(itertools.chain(FeatExt.parameters(), DepthEst.parameters(), FeatEmbd.parameters()), lr=1e-3, betas=(0.9, 0.999))
crit_cls, crit_dep = nn.BCEWithLogitsLoss(), nn.MSELoss()
W_depth, W_metatest, meta_step = 10, 1, 1e-3
rng = random.Random(args.seed)
t0 = time.time()
for it in range(steps):
    doms = []
    for di in range(3):
        g = np.concatenate([split.draw((di, c), bs) for c in (1, 0)])
        doms.append((make_input(g), torch.from_numpy(split.label[g]).float().to(dev), depth_label(g)))
    order = list(range(3)); rng.shuffle(order)
    train_d, test_d = order[:2], order[2]
    l_dep_tr = l_cls_tr = 0.0
    adapted = []
    for d in train_d:
        x, y, dg = doms[d]
        p = torch.randperm(len(x), device=dev); x, y, dg = x[p], y[p], dg[p]
        feat_all, feat = FeatExt(x)
        pred = FeatEmbd(feat)
        l_cls = crit_cls(pred.squeeze(), y); l_dep = crit_dep(DepthEst(feat_all), dg)
        l_dep_tr = l_dep_tr + l_dep; l_cls_tr = l_cls_tr + l_cls
        for p_ in FeatEmbd.parameters():
            if p_.grad is not None:
                p_.grad.zero_()
        grads = torch.autograd.grad(l_cls, FeatEmbd.parameters(), create_graph=True)
        fast = FeatEmbd.cloned_state_dict()
        for (k, v), gr in zip(FeatEmbd.named_parameters(), grads):
            fast[k] = v - meta_step * gr
        adapted.append(fast)
    x, y, dg = doms[test_d]
    p = torch.randperm(len(x), device=dev); x, y, dg = x[p], y[p], dg[p]
    feat_all, feat = FeatExt(x)
    l_dep_te = crit_dep(DepthEst(feat_all), dg)
    l_cls_te = sum(crit_cls(FeatEmbd(feat, a).squeeze(), y) for a in adapted)
    loss = (l_cls_tr + W_depth * l_dep_tr) + W_metatest * (l_cls_te + W_depth * l_dep_te)
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 100 == 0:
        print(f"it {it}/{steps} loss {loss.item():.3f} cls_tr {float(l_cls_tr):.3f} dep_tr {float(l_dep_tr):.4f} min {(time.time()-t0)/60:.1f}", flush=True)
FeatExt.eval(); FeatEmbd.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 64):
        sel = split.score_idx[i:i + 64]
        scores[sel] = torch.sigmoid(FeatEmbd(FeatExt(make_input(sel))[1])).view(-1).cpu().numpy()
fb.finish("RFM", args, split, scores, t0, {"steps": steps})
