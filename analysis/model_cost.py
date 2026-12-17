"""Inference cost of every model in the end-of-term plan, measured the same way.

For each model: trainable parameters, FLOPs of one 3x256x256 forward pass in eval mode
(torch.utils.flop_counter total / 1e9, the same convention as analysis/fsl_cost.py), and CPU latency at batch 1 (median and p90 over timed runs
after warm-up, fixed thread count). Latency depends on the machine and its load; the JSON
records the CPU, thread count and torch version so the number can be read in context.

Usage (from the repo root):
    python analysis/model_cost.py --out analysis/results/model_cost_20261217.json
    python analysis/model_cost.py --models fsl_core fsl_improved --runs 50
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from seminar2.models import build_fsl_model, build_fsl_variant, VARIANT_REGISTRY  # noqa: E402

DEFAULT_MODELS = ["erm", "fsl_core", "fsl_core_pruned", "fsl_improved", "fsl_ablation_base", *sorted(VARIANT_REGISTRY)]


def build(name: str) -> torch.nn.Module:
    if name == "erm":
        import torchvision

        net = torchvision.models.resnet18(weights=None)
        net.fc = torch.nn.Linear(512, 2)
        return net
    if name in VARIANT_REGISTRY:
        return build_fsl_variant(name)
    return build_fsl_model(name)


def logits(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    return out["cls_out"] if isinstance(out, dict) else out


def measure(name: str, runs: int, warmup: int) -> dict:
    torch.manual_seed(0)
    model = build(name).eval()
    x = torch.randn(1, 3, 256, 256).clamp(-1, 1)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    with torch.no_grad():
        counter = FlopCounterMode(display=False)
        with counter:
            logits(model, x)
        flops = counter.get_total_flops()
        for _ in range(warmup):
            logits(model, x)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            logits(model, x)
            times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return {
        "model": name,
        "params_M": round(params / 1e6, 3),
        "gflops": round(flops / 1e9, 3),
        "latency_ms_median": round(statistics.median(times), 2),
        "latency_ms_p90": round(times[int(0.9 * (len(times) - 1))], 2),
        "runs": runs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rows = []
    for name in a.models:
        r = measure(name, a.runs, a.warmup)
        rows.append(r)
        print(f"{r['model']:18s} {r['params_M']:7.3f} M  {r['gflops']:6.3f} GFLOPs  "
              f"{r['latency_ms_median']:8.2f} ms (p90 {r['latency_ms_p90']:.2f})", flush=True)
    meta = {
        "input": "1x3x256x256, eval mode, no_grad",
        "gflops_definition": "torch FlopCounterMode total / 1e9, same as analysis/fsl_cost.py",
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "threads": a.threads,
    }
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"meta": meta, "models": rows}, indent=2), encoding="utf-8")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
