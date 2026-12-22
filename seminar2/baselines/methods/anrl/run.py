"""ANRL (Liu et al., ACM MM 2021, "Adaptive normalized representation learning for generalizable face anti-spoofing") on the leave-one-dataset-out protocol.
Network (Framework: FeatExtractor with adaptive BN/IN blocks, classifier, depth estimator) and loss definitions are the authors' code (Tencent/TFace, security/tasks/Face-Anti-Spoofing/ANRL @ 171ec14).
Their train.py is a distributed task bound to csv lists / wandb, so the meta-learning step is re-run here with the SAME update: shuffle the 3 source domains, meta-train on 2 (CE + 0.1 depth MSE
+ 0.001 inter-domain compatible + 0.001 inter-class separable loss, class centres updated by EMA 0.9), gradient step of size 1e-4 on the AttentionNet (balance-factor) parameters only, meta-test on the
remaining domain with those fast weights, total loss = meta-train + meta-test. Input RGB+HSV (6 ch) normalised with mean/std 0.5, 256x256, depth 32x32 (zero for attacks).
THE REPO'S CONFIGS LEAVE optimizer / lr / batch size / scheduler AS PLACEHOLDERS ("learning_rate", "batchsize"): we use Adam lr 1e-3, weight decay 5e-5, 10 real + 10 attack faces per domain and step,
constant lr. State this in the report. Pseudo-depth from make_depth.py (dense 3D face fit with 3DDFA-V2, not PRNet): a deviation to state. Score = softmax[:, 1]. Steps fixed (default 2000), final step used.
"""
import importlib.util, random, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("ANRL", steps=2000, batch=10)
args = ap.parse_args()
if not args.depth:
    sys.exit("--depth depth.npz (python make_depth.py ...) is required")
repo = fb.find_repo("TFace", args.repo)
sec = repo / "security"
anrl = sec / "tasks" / "Face-Anti-Spoofing" / "ANRL"
sys.path.insert(0, str(anrl)); sys.path.insert(0, str(sec))
import types
# `common.utils` pulls in distributed / logging helpers we do not need: load only what the model and loss import
for pkg in ("common", "common.utils", "common.losses"):
    sys.modules[pkg] = types.ModuleType(pkg); sys.modules[pkg].__path__ = [str(sec / pkg.replace(".", "/"))]


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m


_load("common.utils.model_init", sec / "common/utils/model_init.py")
EuclideanLoss = _load("common.losses.euclidean_loss", sec / "common/losses/euclidean_loss.py").EuclideanLoss
from models import Framework

dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke, depth=args.depth)
steps = 1 if args.smoke else args.steps
bs = 2 if args.smoke else args.batch
if args.smoke:
    for g in split.groups:
        split.groups[g] = split.groups[g][:max(bs, 2)]; split._perm[g] = split.groups[g].copy()


def make_input(idx):
    rgb = split.x[idx]
    hsv = np.stack([np.asarray(Image.fromarray(a).convert("HSV")) for a in rgb])
    t = torch.from_numpy(np.ascontiguousarray(np.concatenate([rgb, hsv], axis=-1))).to(dev).permute(0, 3, 1, 2).float() / 255.0
    return (t - 0.5) / 0.5


def depth_label(idx):
    d = torch.from_numpy(split.depth[idx]).to(dev).float() / 255.0
    return d * torch.from_numpy(split.label[idx]).to(dev).float().view(-1, 1, 1)


model = Framework(in_ch=6, mid_ch=384, AdapNorm=True, AdapNorm_attention_flag="1layer", model_initial="kaiming").to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-5)
ce, mse, euc = nn.CrossEntropyLoss(), nn.MSELoss(), EuclideanLoss(reduction="mean")
W_DEPTH, W_DOM, W_DIS, META_STEP = 0.1, 0.001, 0.001, 1e-4
rng = random.Random(args.seed)
center_real = torch.ones(3, 384, device=dev); center_fake = torch.ones(3, 384, device=dev)


def domain_losses(out, depth, feat, y, dgt, index):
    n_real = feat.shape[0] // 2                                          # real faces first, then attacks
    l1 = ce(out, y); l2 = mse(depth.squeeze(1), dgt)
    fr = F.adaptive_avg_pool2d(feat[:n_real], 1).flatten(1); ff = F.adaptive_avg_pool2d(feat[n_real:], 1).flatten(1)
    center_real[index] = center_real[index] * 0.9 + fr.mean(0).detach() * 0.1
    center_fake[index] = center_fake[index] * 0.9 + ff.mean(0).detach() * 0.1
    aa = euc(fr, center_real[index].detach())
    ab = sum(euc(fr, center_real[k].detach()) for k in range(3) if k != index)
    l_dom = ab / 2 - aa
    l_dis = aa - euc(fr, center_fake[index].detach()) - euc(ff, center_real[index].detach())
    return l1, l2, l_dom, l_dis


def total(parts):
    l1, l2, ld, ls = parts
    return l1 + l2 * W_DEPTH + ld * W_DOM + ls * W_DIS


t0 = time.time()
model.train()
for it in range(steps):
    doms = []
    for di in range(3):
        g = np.concatenate([split.draw((di, 1), bs), split.draw((di, 0), bs)])
        doms.append((make_input(g), torch.from_numpy(split.label[g]).long().to(dev), depth_label(g)))
    order = list(range(3)); rng.shuffle(order)
    tr_d, te_d = order[:2], order[2:]
    parts = [0, 0, 0, 0]
    for d in tr_d:
        x, y, dg = doms[d]
        out, depth, feat = model(x)
        for k, v in enumerate(domain_losses(out, depth, feat, y, dg, d)):
            parts[k] = parts[k] + v
    train_loss = total(parts)
    att = [v for k, v in model.FeatExtractor.named_parameters() if "AttentionNet" in k]
    grads = torch.autograd.grad(train_loss, att, create_graph=True, allow_unused=True)
    fast = {k: v for k, v in model.FeatExtractor.state_dict().items() if "AttentionNet" in k}
    for key, gr in zip(list(fast), grads):
        fast[key] = fast[key] - META_STEP * (gr if gr is not None else 0)
    parts = [0, 0, 0, 0]
    for d in te_d:
        x, y, dg = doms[d]
        out, depth, feat = model(x, fast)
        for k, v in enumerate(domain_losses(out, depth, feat, y, dg, d)):
            parts[k] = parts[k] + v
    loss = train_loss + total(parts)
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 100 == 0:
        print(f"it {it}/{steps} loss {loss.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
model.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 64):
        sel = split.score_idx[i:i + 64]
        scores[sel] = torch.softmax(model(make_input(sel))[0], dim=1)[:, 1].cpu().numpy()
fb.finish("ANRL", args, split, scores, t0, {"steps": steps})
