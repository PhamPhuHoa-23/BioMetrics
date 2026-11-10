"""Measure inference cost of the official FSL model (Cao & Ma, WACV 2025).

Counts parameters and FLOPs per sub-module at inference, and checks whether
the decoder blocks 2-3 can be dropped at inference without changing output.
"""
import sys, time
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, sys.argv[1])  # path to UniDefense repo
from model.fsl import FSL

torch.manual_seed(0)
m = FSL(num_classes=2, mid_depth=256, drop_rate=0.5, freq_norm="ortho",
        patch_size=16, mc_steps=3, pretrained=None).eval()
x = torch.randn(1, 3, 256, 256).clamp(-1, 1)


def nparams(mod):
    return sum(p.numel() for p in mod.parameters())

groups = {
    "encoder (ResNet-18 conv1..layer3)": [m.extractor],
    "decoder block1 (needed by SIM)": [m.dec_block1],
    "decoder blocks 2-3 (train-only)": [m.dec_block2, m.dec_block3],
    "SIM projections theta, phi": [m.theta, m.phi],
    "embedding blocks + classifier": [m.emb_block1, m.emb_block2, m.bottleneck, m.classifier],
}
total_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f"trainable params total: {total_p/1e6:.2f} M")
for k, mods in groups.items():
    print(f"  {k:40s} {sum(nparams(t) for t in mods)/1e6:6.2f} M")


def pruned_forward(model, x):
    """Same as FSL.forward in eval mode but without dec_block2/3."""
    _, f2, f3 = model.extractor(x)
    d1 = model.dec_block1(f3)
    corr = model.attention_corr(f2, d1, f3.shape)
    att = model.attention_head(corr, f3)
    e = model.emb_block2(model.emb_block1(att))
    e = F.adaptive_avg_pool2d(e, 1).flatten(1)
    b = model.dropout(model.act(model.bottleneck(e)))
    return model.classifier(b)


with torch.no_grad():
    fc = FlopCounterMode(display=False)
    with fc:
        out_full = m(x)["cls_out"]
    full = fc.get_total_flops()
    per = fc.get_flop_counts()
    fc2 = FlopCounterMode(display=False)
    with fc2:
        out_pruned = pruned_forward(m, x)
    pruned = fc2.get_total_flops()
    print(f"FLOPs full forward : {full/1e9:.2f} GFLOPs")
    print(f"FLOPs pruned       : {pruned/1e9:.2f} GFLOPs")
    for name in ["FSL.extractor", "FSL.dec_block1", "FSL.dec_block2", "FSL.dec_block3",
                 "FSL.theta", "FSL.phi", "FSL.emb_block1", "FSL.emb_block2", "FSL.classifier"]:
        if name in per:
            print(f"  {name:20s} {sum(per[name].values())/1e9:6.2f} GFLOPs")
    print("max |diff| logits full vs pruned:", (out_full - out_pruned).abs().max().item())

    for fn, lab in [(lambda: m(x), "full"), (lambda: pruned_forward(m, x), "pruned")]:
        for _ in range(3):
            fn()
        t = time.perf_counter()
        for _ in range(20):
            fn()
        print(f"CPU latency {lab}: {(time.perf_counter()-t)/20*1000:.1f} ms/image")
