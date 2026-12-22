"""SA-FAS (Sun et al., CVPR 2023, "Rethinking Domain Generalization for Face Anti-spoofing: Separability and Alignment") on the leave-one-dataset-out protocol.
Model (ResNet18_lgt with one logistic head per source), supervised-contrastive loss and the head-alignment update are the authors' (sunyiyou/SAFAS @ 72436d4).
Replaced: data loading, the GPU-side augmentation (random rotation +-180 deg, random resized crop 0.2-1, flip, two views per image, as in their transforms),
and the checkpoint choice (authors keep the best epoch on the target; here the last step is used). Test view: centred crop of 0.9 of the area (theirs is a random 0.9 crop).
Defaults are the authors': 100 epochs, batch 96, SGD lr 0.005 momentum 0.9 wd 5e-4, StepLR(40, 0.5), supcon weight 0.1, temperature 0.1, alignment from epoch 20 with alpha 0.995.
"""
import math, sys, time, types
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("SA-FAS", steps=0, batch=96)
ap.add_argument("--epochs", type=int, default=100)
args = ap.parse_args()
repo = fb.find_repo("SAFAS", args.repo)
if not args.weights:
    sys.exit("--weights resnet18-5c106cde.pth is required")
sys.path.insert(0, str(repo))
import importlib
# the authors' package names (networks, loss, utils) are imported from the cloned repo
import torch.utils.model_zoo as model_zoo
model_zoo.load_url = lambda url, *a, **k: torch.load(args.weights, map_location="cpu")   # their resnet18() fetches the torchvision weights by URL
from networks import get_model
from loss import supcon_loss

dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke)
tr_idx = np.concatenate([split.groups[g] for g in sorted(split.groups)])
dom_of = {s: i for i, s in enumerate(split.domains)}
dom = np.array([dom_of.get(s, -1) for s in split.source])
iters_per_epoch = max(1, math.ceil(len(tr_idx) / args.batch))
epochs = 1 if args.smoke else args.epochs
total = epochs * iters_per_epoch if not args.steps else args.steps
if args.smoke:
    total = 3; args.batch = 8
model = get_model("ResNet18_lgt", total, 2, pretrained=True, normed_fc=False, use_bias=True, simsiam=False).to(dev)
opt = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4)
bce = nn.BCELoss().to(dev)
MEAN, STD = fb.IMAGENET[0].to(dev), fb.IMAGENET[1].to(dev)


def augment(x_u8, train):
    """uint8 [B,H,W,3] -> normalised [B,3,256,256]; one random affine per image: rotation, random resized crop, flip."""
    t = torch.from_numpy(np.ascontiguousarray(x_u8)).to(dev).permute(0, 3, 1, 2).float() / 255.0
    B = t.shape[0]
    if train:
        phi = (torch.rand(B, device=dev) * 2 - 1) * math.pi
        area = 0.2 + 0.8 * torch.rand(B, device=dev)
        f = area.sqrt()
        flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        shift = (torch.rand(B, 2, device=dev) * 2 - 1) * (1 - f).unsqueeze(1)
    else:
        phi = torch.zeros(B, device=dev); f = torch.full((B,), math.sqrt(0.9), device=dev)
        flip = torch.ones(B, device=dev); shift = torch.zeros(B, 2, device=dev)
    c, s = phi.cos(), phi.sin()
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = c * f * flip; theta[:, 0, 1] = -s * f; theta[:, 1, 0] = s * f * flip; theta[:, 1, 1] = c * f
    theta[:, :, 2] = torch.stack([c * shift[:, 0] - s * shift[:, 1], s * shift[:, 0] + c * shift[:, 1]], 1)
    grid = F.affine_grid(theta, (B, 3, 256, 256), align_corners=False)
    t = F.grid_sample(t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (t - MEAN) / STD


def head_loss(feat, scale, label, uuid):
    heads = [model.fc0, model.fc1, model.fc2]
    losses = []
    for d in range(3):
        m = uuid == d
        if m.any():
            losses.append(bce(heads[d](feat[m], scale[m]).view(-1), label[m]))
        else:
            losses.append(torch.zeros((), device=dev))
    return sum(losses) / 3


rng = np.random.RandomState(args.seed)
t0 = time.time(); order = []
for it in range(total):
    epoch = it // iters_per_epoch
    for g in opt.param_groups:
        g["lr"] = 0.005 * 0.5 ** (epoch // 40)
    if not order:
        order = rng.permutation(tr_idx).tolist()
    sel = np.array([order.pop() for _ in range(min(args.batch, len(order)))])
    model.train()
    v1, v2 = augment(split.x[sel], True), augment(split.x[sel], True)
    lab = torch.tensor(split.label[sel], dtype=torch.float32, device=dev)
    uu = torch.tensor(dom[sel], device=dev)
    feat, scale = model(torch.cat([v1, v2]), out_type="feat", scale=1.0)
    cls = head_loss(feat, scale, torch.cat([lab, lab]), torch.cat([uu, uu]))
    fn = F.normalize(feat); f1, f2 = torch.split(fn, [len(v1), len(v1)])
    sup = supcon_loss(torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1), uu * 10 + lab.long(), temperature=0.1)
    loss = cls + 0.1 * sup
    model.snapshot_weight(); model.zero_grad(); loss.backward(); opt.step()
    if epoch >= 20:
        model.update_weight_v4(alpha=0.995)       # head alignment (the "A" of SA-FAS)
    if it % 50 == 0:
        print(f"it {it}/{total} ep {epoch} cls {cls.item():.3f} supcon {float(sup):.3f} min {(time.time()-t0)/60:.1f}", flush=True)
model.eval()
def predict(t):
    _, _, logit = model(t, out_type="all", scale=1.0)
    return logit.view(-1)
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 96):
        sel = split.score_idx[i:i + 96]
        scores[sel] = predict(augment(split.x[sel], False)).float().cpu().numpy()
fb.finish("SA-FAS", args, split, scores, t0, {"epochs": epochs})
