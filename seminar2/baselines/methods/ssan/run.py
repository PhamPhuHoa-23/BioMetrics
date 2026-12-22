"""SSAN-R (Wang et al., CVPR 2022, "Domain generalization via shuffled style assembly for face anti-spoofing") on the leave-one-dataset-out protocol.
SSAN-R = the ResNet-18 variant that needs NO depth map (cross-entropy + contrastive + domain-adversarial loss). Network and losses are the authors' (wangzhuo2019/SSAN @ f4c2cbc);
their solver.py is hard-wired to csv/bbox lists, DataParallel and per-epoch test-set selection, so the loop is re-run here with the SAME update: two views (the batch and a shuffled copy),
CE on the first view's class head, contrastive loss between x1-x1 and x1-x2 features (label +1 if same class else -1), CE on the 3-way domain head; Adam lr 1e-4, wd 5e-5, batch 16,
StepLR gamma 0.5 at 500/1200 and 1000/1200 of the schedule (their 500-epoch step), ImageNet normalisation + random flip ("I" transform), 256x256, score = softmax[:, 1] of the class head.
Two things in the released code are kept AS IS because they define the published results, but you should know them: (1) their GRL is an nn.Module with a `backward` method, which autograd never
calls, so the gradient is NOT reversed (the domain loss is minimised, not played adversarially); (2) ResnetAdaINBlock.forward overwrites `out` so its two convolutions are unused. Pass --fix-grl
to run the paper's intent (real gradient reversal) instead: report that as a separate row if used. Steps are fixed (default 4000) instead of 1200 epochs; the final step is used (no target-based model selection).
"""
import sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("SSAN", steps=4000, batch=16)
ap.add_argument("--fix-grl", action="store_true", help="real gradient reversal (paper intent); default reproduces the released code (no reversal)")
args = ap.parse_args()
if not args.weights:
    sys.exit("--weights resnet18-*.pth (torchvision ImageNet weights) is required")
repo = fb.find_repo("SSAN", args.repo)
sys.path.insert(0, str(repo))
import torchvision


_orig_r18 = torchvision.models.resnet18


def _r18(pretrained=False, **kw):
    m = _orig_r18()
    m.load_state_dict(torch.load(args.weights, map_location="cpu"))
    return m


torchvision.models.resnet18 = _r18
from networks import get_model
import networks.pub_mod as pub_mod
from loss import ContrastLoss

if args.fix_grl:
    class _Rev(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, c):
            ctx.c = c; return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.c * g, None

    def _fwd(self, x):
        self.iter_num += 1
        c = 2.0 * (self.high - self.low) / (1.0 + np.exp(-self.alpha * self.iter_num / self.max_iter)) - (self.high - self.low) + self.low
        return _Rev.apply(x, float(c))
    pub_mod.GRL.forward = _fwd

dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke)
tr_idx = np.concatenate([split.groups[g] for g in sorted(split.groups)])
dom_of = np.zeros(split.n, np.int64)
for (di, c), g in split.groups.items():
    dom_of[g] = di
steps = 3 if args.smoke else args.steps
bs = 4 if args.smoke else args.batch
model = get_model("SSAN_R", steps).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-5)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(steps * 500 / 1200), int(steps * 1000 / 1200)], gamma=0.5)
ce, contra = nn.CrossEntropyLoss(), ContrastLoss()
rng = np.random.RandomState(args.seed)
t0 = time.time()
model.train()
for it in range(steps):
    sel = rng.choice(tr_idx, bs, replace=False if len(tr_idx) >= bs else True)
    x = fb.to_tensor(split.x[sel], dev, normalise="imagenet", flip=True)
    y = torch.from_numpy(split.label[sel]).to(dev).long(); u = torch.from_numpy(dom_of[sel]).to(dev).long()
    perm = torch.randperm(len(x), device=dev)
    cls11, f11, f12, dom = model(x, x[perm])
    lc = torch.where(y == y[perm], 1, -1)
    loss = ce(cls11, y) + contra(f11, f12, lc) + ce(dom, u)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 100 == 0:
        print(f"it {it}/{steps} loss {loss.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
model.eval()
scores = fb.score_all(lambda t: torch.softmax(model(t, t)[0], dim=1)[:, 1], split, dev, batch=64)
fb.finish("SSAN-fixgrl" if args.fix_grl else "SSAN", args, split, scores, t0, {"steps": steps, "fix_grl": args.fix_grl})
