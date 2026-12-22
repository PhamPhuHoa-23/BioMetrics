"""CF-PAD (Fang and Damer, WACV 2024, "Face presentation attack detection by excavating causal clues and adapting embedding statistics") on the leave-one-dataset-out protocol.
Model (MixStyleResCausalModel: ResNet-18 with MixStyle on layer1/2 and the counterfactual operations), loss and augmentation are the authors' (meilfang/CF-PAD @ 4036580).
Replaced: data loading (arrays instead of csv files) and the absence of any target-set use (the authors' script only evaluates, it does not select on the target).
Authors' defaults: --model_name resnet18 (their default string resnet50d has no entry in their own model_urls), 50 epochs, batch 128, SGD lr 0.001 (backbone) / 0.01 (classifier),
MultiStep [30, 45] x0.5, class-balanced sampling with replacement, 224x224 crops of a 256 resize, p=0.2, ops cs/dropout/replace, mixed precision.
"""
import math, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("CF-PAD", steps=0, batch=128)
ap.add_argument("--epochs", type=int, default=50)
args = ap.parse_args()
repo = fb.find_repo("CF-PAD", args.repo)
if not args.weights:
    sys.exit("--weights resnet18-5c106cde.pth is required")
sys.path.insert(0, str(repo))
import albumentations
from albumentations.pytorch import ToTensorV2
torch.hub.load_state_dict_from_url = lambda url, *a, **k: torch.load(args.weights, map_location="cpu")   # their init downloads the torchvision weights
from model import MixStyleResCausalModel

dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke)
tr_idx = np.concatenate([split.groups[g] for g in sorted(split.groups)])
iters_per_epoch = max(1, len(tr_idx) // args.batch)         # drop_last=True in their loader
epochs = 1 if args.smoke else args.epochs
total = 3 if args.smoke else epochs * iters_per_epoch
if args.smoke:
    args.batch = 8
PRE = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = albumentations.Compose([albumentations.Resize(height=256, width=256), albumentations.RandomCrop(height=224, width=224),
    albumentations.HorizontalFlip(), albumentations.RandomGamma(gamma_limit=(80, 180)),
    albumentations.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20),
    albumentations.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
    albumentations.Normalize(*PRE, always_apply=True), ToTensorV2()])
test_tf = albumentations.Compose([albumentations.Resize(height=224, width=224), albumentations.Normalize(*PRE, always_apply=True), ToTensorV2()])

model = MixStyleResCausalModel(model_name="resnet18", pretrained=True, num_classes=2, prob=0.2).to(dev)
opt = torch.optim.SGD([{"params": model.feature_extractor.parameters()}, {"params": model.classifier.parameters(), "lr": 0.01}],
                      lr=0.001, momentum=0.9, weight_decay=0.0005)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[30, 45], gamma=0.5)
cen = nn.CrossEntropyLoss().to(dev)
use_amp = dev.startswith("cuda")
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
# class-balanced sampling with replacement (their WeightedRandomSampler: weight 1/count of the sample's class)
lab_tr = split.label[tr_idx]
w = np.where(lab_tr == 1, 1.0 / max(1, (lab_tr == 1).sum()), 1.0 / max(1, (lab_tr == 0).sum())); w = w / w.sum()
rng = np.random.RandomState(args.seed)
t0 = time.time()
for it in range(total):
    ep = it // iters_per_epoch
    if it > 0 and it % iters_per_epoch == 0:
        sched.step()
    sel = tr_idx[rng.choice(len(tr_idx), args.batch, p=w)]
    x = torch.stack([train_tf(image=split.x[i])["image"] for i in sel]).to(dev)
    y = torch.tensor(split.label[sel], dtype=torch.float32, device=dev)
    model.train()
    with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
        out, cf_out = model(x, labels=y, cf=["cs", "dropout", "replace"], norm=False)
        l1 = cen(out, y.long()) * 2
        l2 = cen(out - cf_out, y.long())
        l1 = (l1 - 0.001).abs() + 0.001; l2 = (l2 - 0.001).abs() + 0.001
        loss = l1 + l2
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=5, norm_type=2)
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    if it % 50 == 0:
        print(f"it {it}/{total} ep {ep} loss {loss.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
model.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 128):
        sel = split.score_idx[i:i + 128]
        x = torch.stack([test_tf(image=split.x[j])["image"] for j in sel]).to(dev)
        scores[sel] = model(x, cf=None).softmax(dim=1)[:, 1].float().cpu().numpy()
fb.finish("CF-PAD", args, split, scores, t0, {"epochs": epochs})
