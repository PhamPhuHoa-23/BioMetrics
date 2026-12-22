"""CDCN++ (Yu et al., CVPR 2020, "Searching Central Difference Convolutional Networks for Face Anti-Spoofing") on the leave-one-dataset-out protocol.
Model (CDCNpp with Conv2d_cd, theta 0.7) is the authors' (ZitongYu/CDCN @ fd8370e, CVPR2020_paper_codes/models/CDCNs.py). Their train_CDCN.py is Python-2 style (tabs) and hard-wired to
OULU-NPU csv lists and .cuda(), so the training loop is rewritten here with the SAME loss (MSE on the 32x32 depth map + contrastive depth loss with the 8 difference kernels), Adam lr 1e-4,
weight decay 5e-5, StepLR gamma 0.5, inputs (x-127.5)/128, depth labels /255, zero map for attacks. Score = mean of the predicted depth map (their `score_norm`).
Pseudo-depth comes from make_depth.py (dense 3D face fit with 3DDFA-V2, same kind of source as the papers' PRNet but a different network): a deviation to state in the report. Batch 16 / 4000 steps instead of 7 x 1400 epochs of 16-frame clips.
"""
import sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("CDCN", steps=4000, batch=16)
args = ap.parse_args()
if not args.depth:
    sys.exit("--depth depth.npz (python make_depth.py ...) is required")
repo = fb.find_repo("CDCN", args.repo)
sys.path.insert(0, str(repo / "CVPR2020_paper_codes"))
from models.CDCNs import Conv2d_cd, CDCNpp

dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke, depth=args.depth)
tr_idx = np.concatenate([split.groups[g] for g in sorted(split.groups)])
steps = 3 if args.smoke else args.steps
bs = 4 if args.smoke else args.batch
K = torch.tensor([[[1, 0, 0], [0, -1, 0], [0, 0, 0]], [[0, 1, 0], [0, -1, 0], [0, 0, 0]], [[0, 0, 1], [0, -1, 0], [0, 0, 0]],
                  [[0, 0, 0], [1, -1, 0], [0, 0, 0]], [[0, 0, 0], [0, -1, 1], [0, 0, 0]],
                  [[0, 0, 0], [0, -1, 0], [1, 0, 0]], [[0, 0, 0], [0, -1, 0], [0, 1, 0]], [[0, 0, 0], [0, -1, 0], [0, 0, 1]]], dtype=torch.float32).unsqueeze(1).to(dev)


def contrast_depth(m):                      # [B,32,32] -> [B,8,30,30]  (their contrast_depth_conv)
    return F.conv2d(m.unsqueeze(1).expand(-1, 8, -1, -1), K, groups=8)


model = CDCNpp(basic_conv=Conv2d_cd, theta=0.7).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-5)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, steps // 3), gamma=0.5)
mse = nn.MSELoss()
lab_tr = split.label[tr_idx]
w = np.where(lab_tr == 1, 1.0 / max(1, (lab_tr == 1).sum()), 1.0 / max(1, (lab_tr == 0).sum())); w = w / w.sum()
rng = np.random.RandomState(args.seed)
t0 = time.time()
model.train()
for it in range(steps):
    sel = tr_idx[rng.choice(len(tr_idx), bs, p=w)]
    x = torch.from_numpy(np.ascontiguousarray(split.x[sel])).to(dev).permute(0, 3, 1, 2).float()
    dmap = torch.from_numpy(split.depth[sel]).to(dev).float() / 255.0
    dmap = dmap * torch.from_numpy(split.label[sel]).to(dev).float().view(-1, 1, 1)           # attacks -> zero map
    flip = torch.rand(len(sel), device=dev) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x); dmap = torch.where(flip.view(-1, 1, 1), dmap.flip(-1), dmap)
    x = (x - 127.5) / 128
    out = model(x)[0]
    loss = mse(out, dmap) + mse(contrast_depth(out), contrast_depth(dmap))
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 100 == 0:
        print(f"it {it}/{steps} loss {loss.item():.4f} min {(time.time()-t0)/60:.1f}", flush=True)
model.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 32):
        sel = split.score_idx[i:i + 32]
        x = (torch.from_numpy(np.ascontiguousarray(split.x[sel])).to(dev).permute(0, 3, 1, 2).float() - 127.5) / 128
        scores[sel] = model(x)[0].flatten(1).mean(1).cpu().numpy()
fb.finish("CDCN", args, split, scores, t0, {"steps": steps})
