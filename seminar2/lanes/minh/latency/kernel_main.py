"""GPU latency, batch 1, float32, eval, no_grad: official FSL (full and without decoder blocks 2-3), the lite model, ResNet-18."""
import base64, json, subprocess, sys, time, os
T = "/kaggle/tmp/lat"; os.makedirs(T, exist_ok=True)
open(f"{T}/fsl_core.py", "wb").write(base64.b64decode("@@CORE@@"))
subprocess.run(f"pip install -q timm==0.9.16 --no-deps; git clone -q https://github.com/VISION-SJTU/UniDefense {T}/U && cd {T}/U && git checkout -q 6213c4e", shell=True, check=True)
sys.path[:0] = [T, f"{T}/U"]
import torch, timm, torch.nn.functional as F
from model.fsl import FSL
from fsl_core import build_fsl_model
torch.manual_seed(0)
full = FSL(num_classes=2, mid_depth=256, drop_rate=0.5, freq_norm="ortho", patch_size=16, mc_steps=3, pretrained=None)


def pruned(x, m=full):
    _, f2, f3 = m.extractor(x)
    a = m.attention_head(m.attention_corr(f2, m.dec_block1(f3), f3.shape), f3)
    e = F.adaptive_avg_pool2d(m.emb_block2(m.emb_block1(a)), 1).flatten(1)
    return m.classifier(m.dropout(m.act(m.bottleneck(e))))


lite = build_fsl_model("fsl_improved"); erm = timm.create_model("resnet18", num_classes=2)
for m in (full, lite, erm): m.eval().cuda()
fns = {"fsl_full": full, "fsl_pruned": pruned, "fsl_lite": lite, "resnet18": erm}
x = torch.randn(1, 3, 256, 256).clamp(-1, 1).cuda()
runs = {k: [] for k in fns}
with torch.no_grad():
    d = (full(x)["cls_out"] - pruned(x)).abs().max().item()
    for f in fns.values():
        for _ in range(50): f(x)
    for rep in range(5):
        for k, f in fns.items():
            for _ in range(200):
                torch.cuda.synchronize(); t = time.perf_counter(); f(x); torch.cuda.synchronize(); runs[k].append((time.perf_counter() - t) * 1e3)
q = lambda v, p: sorted(v)[int(p * (len(v) - 1))]
out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "n": 1000, "max_logit_diff_pruned": d,
       "nvidia_smi": subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.split(" (UUID")[0],
       "ms": {k: {"median": q(v, .5), "p5": q(v, .05), "p95": q(v, .95)} for k, v in runs.items()}}
json.dump(out, open("/kaggle/working/latency.json", "w"), indent=1); print(json.dumps(out))
