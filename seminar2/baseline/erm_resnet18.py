"""Plain ResNet-18 binary classifier (ERM) on the same prepared data as FSL.

Scope: written for the NUAA track (one source domain, one image per "video"). For OCIM it would need
three source domains, 10 live + 10 spoof per domain, and per-video score averaging.
Matches the FSL run where it matters: ImageNet ResNet-18 weights, the OCIM
train/test transforms, AdamW lr 1e-4 / weight decay 5e-5, 20 images per step
(10 live + 10 spoof), the same number of steps and validation interval, and the
metric code of the official repo (utils/statistic.cal_metrics, threshold "auto").
Model selection follows the official engine: keep the step maximising AUC - HTER
on the test domain; the last step is also reported because that rule peeks at
the test set.

  python erm_resnet18.py --repo UniDefense --data-cfg config/ocim/data.yml --steps 3000 --val 250 --seed 2022 --out res.json
"""
import argparse
import json
import os
import random
import sys

import albumentations as A
import cv2
import lmdb
import numpy as np
import torch
import torch.nn as nn
import torchvision
import yaml
from albumentations.pytorch import ToTensorV2


def load_split(root, xroot):
    items = []
    for lab, fn in ((0, "real_5points.pickle"), (1, "fake_5points.pickle")):
        items += [(l.split()[0], lab) for l in torch.load(f"{root}/{xroot}/lists/{fn}", weights_only=False)]
    return items, lmdb.open(f"{root}/lmdb/{xroot}", readonly=True, max_readers=64).begin()


def read(tx, xroot, rel):
    buf = tx.get(rel.replace(xroot, xroot + "_crop", 1).encode())
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), 1), cv2.COLOR_BGR2RGB)


def main(a):
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    sys.path.insert(0, a.repo)
    from utils.statistic import cal_metrics
    cfg = yaml.safe_load(open(a.data_cfg))
    root = cfg["root"]
    tr_x, te_x = cfg[cfg["train_dataset"][0] + "_root"], cfg[cfg["test_dataset"][0] + "_root"]
    train, ttx = load_split(root, tr_x)
    test, etx = load_split(root, te_x)
    live = [r for r, l in train if l == 0]; spoof = [r for r, l in train if l == 1]
    t_train = A.Compose([A.RandomResizedCrop(height=256, width=256, scale=(0.2, 1.0), interpolation=2), A.HorizontalFlip(),
                         A.Normalize(mean=(0.5,) * 3, std=(0.5,) * 3), ToTensorV2()])
    t_test = A.Compose([A.Resize(256, 256), A.Normalize(mean=(0.5,) * 3, std=(0.5,) * 3), ToTensorV2()])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    net = torchvision.models.resnet18()
    net.load_state_dict(torch.load(f"{a.repo}/ckpt/resnet18-5c106cde.pth", weights_only=False))
    net.fc = nn.Linear(512, 2)
    net = net.to(dev)
    # same optimiser as the FSL config: AdamW, amsgrad, weight decay only on >1-D parameters
    decay = [p for p in net.parameters() if p.ndim > 1]
    no_decay = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 5e-5}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=1e-4, betas=(0.9, 0.999), amsgrad=True)
    ce = nn.CrossEntropyLoss()

    @torch.no_grad()
    def evaluate():
        net.eval(); probs, tg = [], []
        for i in range(0, len(test), 128):
            b = test[i:i + 128]
            x = torch.stack([t_test(image=read(etx, te_x, r))["image"] for r, _ in b]).to(dev)
            probs += torch.softmax(net(x), 1)[:, 0].tolist()  # live probability, as the repo's metric expects
            tg += [l for _, l in b]
        net.train()
        m = cal_metrics(np.array(tg), np.array(probs), threshold="auto")
        return {"auc": float(m["AUC"]), "hter": float(m["ACER"]), "eer": float(m["EER"])}

    evals = []
    net.train()
    for step in range(1, a.steps + 1):
        batch = [(r, 0) for r in random.sample(live, 10)] + [(r, 1) for r in random.sample(spoof, 10)]
        x = torch.stack([t_train(image=read(ttx, tr_x, r))["image"] for r, _ in batch]).to(dev)
        y = torch.tensor([l for _, l in batch], device=dev)
        loss = ce(net(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % a.val == 0:
            e = evaluate(); e["step"] = step; evals.append(e)
            if a.save_best and e["auc"] - e["hter"] >= max(v["auc"] - v["hter"] for v in evals):
                torch.save(net.state_dict(), a.save_best)
            json.dump({"partial": True, "evals": evals}, open(a.out, "w"))
            print(f"ERM step {step} loss {loss.item():.4f} AUC {e['auc']:.4f} HTER {e['hter']:.4f}", flush=True)
    best = max(evals, key=lambda e: e["auc"] - e["hter"])
    json.dump({"model": "ERM ResNet-18", "seed": a.seed, "steps": a.steps, "evals": evals,
               "best_by_code_rule": best, "final": evals[-1]}, open(a.out, "w"), indent=1)
    if a.save_final:
        torch.save(net.state_dict(), a.save_final)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data-cfg", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--val", type=int, default=250)
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-best", help="save the state_dict of the step chosen by the code rule")
    ap.add_argument("--save-final", help="save the state_dict of the last step")
    main(ap.parse_args())
