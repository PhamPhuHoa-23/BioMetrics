"""LMFD-PAD (Fang et al., WACV 2022, "Learnable multi-level frequency decomposition and hierarchical attention mechanism for generalized face presentation attack detection")
on the leave-one-dataset-out protocol. Model (FAD_HAM_Net, ResNet-50 backbone), losses (weighted focal + smooth-L1 on the 14x14 map) and augmentation are the authors'
(meilfang/LMFD-PAD @ 47d699a). Replaced: data loading, and early stopping / best-weights choice, which the authors do on the TARGET test set; here it is done on the held-out
source videos (patience 15, best source-val AUC). Authors' defaults: 100 epochs max, batch 64, SGD lr 0.001 nesterov momentum 0.9 wd 1e-4, constant lr (their scheduler is never stepped),
map loss weight 1 for epochs < 5 and 100 afterwards. The ImageNet ResNet-50 weights are downloaded by the authors' code (needs internet) unless --weights50 is given.
"""
import sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("LMFD-PAD", steps=0, batch=64)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--patience", type=int, default=15)
ap.add_argument("--weights50", default="", help="local torchvision resnet50-19c8e357.pth (otherwise downloaded by the authors' code)")
args = ap.parse_args()
repo = fb.find_repo("LMFD-PAD", args.repo)
sys.path.insert(0, str(repo))
import albumentations
from albumentations.pytorch import ToTensorV2
if args.weights50:
    torch.hub.load_state_dict_from_url = lambda url, *a, **k: torch.load(args.weights50, map_location="cpu")
from model.mfad import FAD_HAM_Net

dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke)
tr_idx = np.concatenate([split.groups[g] for g in sorted(split.groups)])
rng = np.random.RandomState(args.seed)
iters_per_epoch = max(1, int(np.ceil(len(tr_idx) / args.batch)))
epochs = 1 if args.smoke else args.epochs
if args.smoke:
    args.batch = 4
PRE = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = albumentations.Compose([albumentations.SmallestMaxSize(max_size=256), albumentations.CenterCrop(height=224, width=224),
    albumentations.HorizontalFlip(), albumentations.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=0.1, p=0.5),
    albumentations.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.15),
    albumentations.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=15, val_shift_limit=15),
    albumentations.CoarseDropout(max_holes=2, max_height=8, max_width=8, min_holes=2, min_height=8, min_width=8, fill_value=0, p=0.5),
    albumentations.Normalize(*PRE), ToTensorV2()])
test_tf = albumentations.Compose([albumentations.SmallestMaxSize(max_size=256), albumentations.CenterCrop(height=224, width=224),
    albumentations.Normalize(*PRE), ToTensorV2()])
model = FAD_HAM_Net(pretrain=True, variant="resnet50").to(dev)
opt = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, nesterov=True, weight_decay=0.0001)
smooth = nn.SmoothL1Loss().to(dev)
ALPHA = torch.tensor([0.5, 0.5], device=dev)


def focal(inputs, targets, gamma=2):      # the authors' WeightedFocalLoss(alpha=.5, gamma=2), written without their hard-coded .cuda()
    bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    at = ALPHA.gather(0, targets.long().view(-1))
    return (at * (1 - torch.exp(-bce)) ** gamma * bce).mean()


def score_idx(idx, bs=64):
    model.eval(); out = np.zeros(split.n, np.float32)
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            sel = idx[i:i + bs]
            x = torch.stack([test_tf(image=split.x[j])["image"] for j in sel]).to(dev)
            out[sel] = torch.sigmoid(model(x)[0]).view(-1).float().cpu().numpy()
    return out


use_amp = dev.startswith("cuda")
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
best, best_state, bad, t0 = -1, None, 0, time.time()
for ep in range(1, epochs + 1):
    w1 = 100 if ep >= 5 else 1
    order = rng.permutation(tr_idx)
    model.train()
    for i in range(0, 3 * args.batch if args.smoke else len(order), args.batch):
        sel = order[i:i + args.batch]
        if len(sel) < 2:
            continue
        x = torch.stack([train_tf(image=split.x[j])["image"] for j in sel]).to(dev)
        y = torch.tensor(split.label[sel], dtype=torch.float32, device=dev)
        mp = y.view(-1, 1, 1).expand(-1, 14, 14).contiguous()
        model.zero_grad()
        with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
            pred, map_y = model(x)
            l1 = focal(torch.squeeze(pred).float().view(-1), y)
            l2 = smooth(map_y.float(), mp.view_as(map_y.float()) if map_y.shape != mp.shape else mp) * w1
            loss = l1 + l2
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    s = score_idx(split.val_idx)
    a = fb.auc(split.label[split.val_idx], s[split.val_idx])
    a = 0.0 if a != a else a
    print(f"epoch {ep}/{epochs} loss {loss.item():.3f} source-val AUC {a:.4f} min {(time.time()-t0)/60:.1f}", flush=True)
    if a > best:
        best, bad = a, 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= args.patience:
            print("early stop on the source validation set at epoch", ep, flush=True); break
model.load_state_dict(best_state)
scores = score_idx(split.score_idx)
fb.finish("LMFD-PAD", args, split, scores, t0, {"epochs_run": ep})
