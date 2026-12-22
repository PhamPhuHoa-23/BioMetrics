"""SSDG (Jia et al., CVPR 2020) on the leave-one-dataset-out protocol.
Model, discriminator and triplet loss are the authors' (SSDG-CVPR2020 @ c268920); only the data loading and the checkpoint/threshold
choice are replaced (the authors' script selects the best model on the target set; here the last step is used).
Hyper-parameters are the authors' defaults from experiment/*/config.py: SGD lr 0.01 (x0.1, x0.01 by their schedule), momentum 0.9,
weight decay 5e-4, 4000 iterations, 10 images per (source, class), lambda_triplet 1, lambda_adreal 0.5, ResNet-18 backbone.
  python methods/ssdg/run.py --faces ext.npz,ext2.npz --target msu --seed 2022 --weights resnet18-5c106cde.pth --out-dir scores
"""
import importlib.util, sys, time, types
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("SSDG", steps=4000, batch=10)
args = ap.parse_args()
repo = fb.find_repo("SSDG-CVPR2020", args.repo)
if not args.weights:
    sys.exit("--weights resnet18-5c106cde.pth is required (the authors' file name is the torchvision ImageNet ResNet-18)")
if args.smoke:
    args.steps = 6


GRL_NEW = '''class _GRLFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = coeff
        return x * 1.0

    @staticmethod
    def backward(ctx, g):
        return -ctx.coeff * g, None

class GRL(nn.Module):   # same schedule as the authors' class; rewritten because the old-style autograd Function no longer exists in PyTorch
    def __init__(self):
        super().__init__()
        self.iter_num = 0
        self.alpha = 10
        self.low = 0.0
        self.high = 1.0
        self.max_iter = %d  # the authors set this equal to max_iter of config.py

    def forward(self, input):
        self.iter_num += 1
        coeff = float(2.0 * (self.high - self.low) / (1.0 + np.exp(-self.alpha * self.iter_num / self.max_iter)) - (self.high - self.low) + self.low)
        return _GRLFn.apply(input, coeff)

'''


def load(path, name, patch=None, grl=None):
    src = Path(path).read_text(encoding="utf-8")
    for a, b in (patch or {}).items():
        assert a in src, a
        src = src.replace(a, b)
    if grl:
        i, j = src.index("class GRL("), src.index("class Discriminator(")
        src = src[:i] + GRL_NEW % grl + src[j:]
    mod = types.ModuleType(name); mod.__file__ = str(path)
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


dg = load(repo / "models" / "DGFAS.py", "DGFAS", {"/home/jiayunpei/SSDG_github/pretrained_model/resnet18-5c106cde.pth": args.weights.replace("\\", "/")}, grl=args.steps)
tl = load(repo / "loss" / "hard_triplet_loss.py", "hard_triplet_loss",
          {'device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")': "device = labels.device"})   # follow the labels' device (the original always uses cuda:0)
fb.seed_all(args.seed)
dev = args.device
split = fb.Split(args.faces, args.target, smoke=args.smoke)
net = dg.DG_model("resnet18").to(dev)
ad_real = dg.Discriminator().to(dev)
triplet = tl.HardTripletLoss(margin=0.1, hardest=False).to(dev)
ce = nn.CrossEntropyLoss().to(dev)
opt = torch.optim.SGD([{"params": [p for p in net.parameters() if p.requires_grad], "lr": 0.01},
                       {"params": [p for p in ad_real.parameters() if p.requires_grad], "lr": 0.01}], lr=0.01, momentum=0.9, weight_decay=5e-4)
init_lr = [g["lr"] for g in opt.param_groups]
NORM = True
t0 = time.time()
for it in range(args.steps + 1):
    epoch = 1 + it // 10                     # the authors' "epoch" = 10 iterations
    for g, l0 in zip(opt.param_groups, init_lr):   # their adjust_learning_rate(lr_epoch_1=0, lr_epoch_2=150)
        g["lr"] = l0 * (0.1 if epoch <= 150 else 0.01)
    net.train(); ad_real.train(); opt.zero_grad()
    idx, dom, lab, n_real = [], [], [], []
    for di in range(3):                       # order of the authors' batch: src1 real, src1 fake, src2 real, ...
        for c in (1, 0):
            g = split.draw((di, c), args.batch); idx.append(g); dom += [di] * len(g); lab += [c] * len(g)
            if c == 1: n_real.append(len(g))
    idx = np.concatenate(idx); lab_t = torch.tensor(lab, device=dev); dom = np.array(dom)
    x = fb.to_tensor(split.x[idx], dev, flip=True)
    out, feat = net(x, NORM)
    # real features of the three sources go to the discriminator (single-side adversarial learning)
    real_mask = torch.tensor(np.array(lab) == 1, device=dev)
    ad_out = ad_real(feat[real_mask])
    ad_lab = torch.tensor(dom[np.array(lab) == 1], device=dev)
    adv = ce(ad_out, ad_lab)
    # unbalanced triplet: all real = domain 0, fake of source d = d + 1
    tri_lab = torch.tensor(np.where(np.array(lab) == 1, 0, dom + 1), device=dev)
    tri = triplet(feat, tri_lab)
    cls = ce(out, lab_t)
    loss = cls + 1.0 * tri + 0.5 * adv
    loss.backward(); opt.step()
    if it % 200 == 0:
        print(f"it {it} cls {cls.item():.3f} tri {tri.item():.3f} adv {adv.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
net.eval()
scores = fb.score_all(lambda t: F.softmax(net(t, NORM)[0], dim=1)[:, 1], split, dev)
fb.finish("SSDG", args, split, scores, t0)
