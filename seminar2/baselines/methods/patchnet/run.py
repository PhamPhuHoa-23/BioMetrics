"""PatchNet (Wang et al., CVPR 2022, "PatchNet: A Simple Face Anti-Spoofing Framework via Fine-Grained Patch Recognition") on the leave-one-dataset-out protocol.
The authors released no code. Source: the community re-implementation filonenkoa/fas-patchnet (UNOFFICIAL, @ 6183db3): we take its loss (PatchLoss = asymmetric AM-softmax on two
augmented views + similarity loss between the two descriptors) and its hyper-parameters (AdamW lr 2e-4, wd 5e-5, descriptor 128, s=30, m_l=0.4, m_s=0.1, class-balanced sampler).
Changed: backbone = torchvision ResNet-18 (the paper's backbone; the community repo ships only EfficientFormer / FastViT), arrays instead of csv files, no cosine-restart schedule
(plain cosine decay over the steps), and the score is the softmax of the cosine logits (the repo's predict() does not normalise the descriptor at test time, which does not match its training loss).
Must be reported as "community re-implementation of PatchNet", not the authors' code.
"""
import sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import fasbench as fb

ap = fb.base_parser("PatchNet", steps=2000, batch=64)
args = ap.parse_args()
repo = fb.find_repo("fas-patchnet", args.repo)
if not args.weights:
    sys.exit("--weights resnet18-*.pth (torchvision ImageNet weights) is required")
sys.path.insert(0, str(repo))
import importlib.util
spec = importlib.util.spec_from_file_location("patch_losses", repo / "metrics" / "losses.py")
losses = importlib.util.module_from_spec(spec); spec.loader.exec_module(losses)      # their PatchLoss / AdMSoftmaxLoss
import albumentations
from albumentations.pytorch import ToTensorV2
import torchvision

dev = args.device
fb.seed_all(args.seed)
split = fb.Split(args.faces, args.target, smoke=args.smoke)
tr_idx = np.concatenate([split.groups[g] for g in sorted(split.groups)])
steps = 3 if args.smoke else args.steps
if args.smoke:
    args.batch = 8
PRE = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = albumentations.Compose([albumentations.Resize(height=232, width=232), albumentations.RandomCrop(height=224, width=224), albumentations.HorizontalFlip(),
    albumentations.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
    albumentations.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.8),
    albumentations.GaussianBlur(blur_limit=(3, 5), p=0.2),
    albumentations.Normalize(*PRE), ToTensorV2()])
test_tf = albumentations.Compose([albumentations.Resize(height=232, width=232), albumentations.CenterCrop(height=224, width=224), albumentations.Normalize(*PRE), ToTensorV2()])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18()
        r.load_state_dict(torch.load(args.weights, map_location="cpu"))
        self.backbone = nn.Sequential(*list(r.children())[:-1], nn.Flatten(), nn.Linear(512, 128))
        self.patch_loss = losses.PatchLoss(alpha1=1.0, alpha2=1.0, s=30.0, m_l=0.4, m_s=0.1, descriptor_size=128)

    def descriptors(self, x):
        return self.backbone(x)

    def predict(self, d):
        return F.softmax(self.patch_loss.amsm_loss.s * self.patch_loss.amsm_loss.fc(F.normalize(d, dim=1)), dim=-1)


model = Net().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=5e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
lab_tr = split.label[tr_idx]
w = np.where(lab_tr == 1, 1.0 / max(1, (lab_tr == 1).sum()), 1.0 / max(1, (lab_tr == 0).sum())); w = w / w.sum()
rng = np.random.RandomState(args.seed)
t0 = time.time()
model.train()
for it in range(steps):
    sel = tr_idx[rng.choice(len(tr_idx), args.batch, p=w)]
    x1 = torch.stack([train_tf(image=split.x[i])["image"] for i in sel]).to(dev)
    x2 = torch.stack([train_tf(image=split.x[i])["image"] for i in sel]).to(dev)
    y = torch.tensor(split.label[sel], dtype=torch.long, device=dev)       # 1 = live (bona fide), as in the repo
    loss = model.patch_loss(model.descriptors(x1), model.descriptors(x2), y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 100 == 0:
        print(f"it {it}/{steps} loss {loss.item():.3f} min {(time.time()-t0)/60:.1f}", flush=True)
model.eval()
scores = np.zeros(split.n, np.float32)
with torch.no_grad():
    for i in range(0, len(split.score_idx), 128):
        sel = split.score_idx[i:i + 128]
        x = torch.stack([test_tf(image=split.x[j])["image"] for j in sel]).to(dev)
        scores[sel] = model.predict(model.descriptors(x))[:, 1].float().cpu().numpy()
fb.finish("PatchNet", args, split, scores, t0, {"steps": steps})
