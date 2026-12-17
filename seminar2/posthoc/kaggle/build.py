"""Build the Kaggle kernels of the post-hoc study and the NUAA split audit.

The NUAA Drive id is read from a file outside the repository (--nuaa-id-file) and baked into the kernel file only;
always build into a directory outside the repository (the NUAA terms forbid sharing the link).

  python build.py OUT --audit --owner trunkdabest --slug bm-ph-nuaa-audit --nuaa-id-file /path/id.txt
  python build.py OUT --posthoc --owner trunkdabest --slug bm-ph-fsl-a --nuaa-id-file /path/id.txt \
      --models fsl_nuaa_best_s2022,fsl_nuaa_best_s2025 [--ckpt-dataset trunkdabest/biometrics-s2-nuaa-allseeds-ckpt]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CROSS = ["tapakah68/anti-spoofing", "trainingdatapro/anti-spoofing-live", "tapakah68/monitors-replay-attacks-dataset",
         "axondata/liveness-detection-real-and-display-attacks-5k", "axondata/3d-mannequin-dataset-for-liveness-detection"]

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--owner", required=True)
ap.add_argument("--slug", required=True)
ap.add_argument("--nuaa-id-file", required=True)
ap.add_argument("--audit", action="store_true")
ap.add_argument("--posthoc", action="store_true")
ap.add_argument("--models", default="")
ap.add_argument("--ckpt-dataset", default="trunkdabest/biometrics-s2-nuaa-allseeds-ckpt")
ap.add_argument("--budget-h", type=float, default=10.5)
a = ap.parse_args()
assert a.slug.startswith("bm-ph-") and len(a.slug) <= 50
out = Path(a.out).resolve()
assert ROOT not in out.parents and out != ROOT, "build outside the repository: the kernel file holds the NUAA id"
out.mkdir(parents=True, exist_ok=True)
nid = Path(a.nuaa_id_file).read_text(encoding="utf-8").strip()
head = f"NUAA_ID = {nid!r}\n"
if a.audit:
    body = (HERE / "audit_main.py").read_text(encoding="utf-8")
    sources = []
elif a.posthoc:
    bundle = {"posthoc_core.py": (HERE.parent / "core.py").read_text(encoding="utf-8"),
              "infer.py": (ROOT / "seminar2/demo/infer.py").read_text(encoding="utf-8")}
    models = [m for m in a.models.split(",") if m]
    assert models, "--models is required with --posthoc"
    head += f"MODELS = {models!r}\nBUDGET_H = {a.budget_h!r}\nBUNDLE = {json.dumps(bundle)}\n"
    body = (HERE / "posthoc_main.py").read_text(encoding="utf-8")
    sources = [a.ckpt_dataset] + CROSS
else:
    raise SystemExit("choose --audit or --posthoc")
(out / "kernel.py").write_text(head + "\n" + body, encoding="utf-8")
meta = {"id": f"{a.owner}/{a.slug}", "title": a.slug, "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
        "dataset_sources": sources, "competition_sources": [], "kernel_sources": []}
(out / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
print("built", out / "kernel.py", (out / "kernel.py").stat().st_size, "bytes")
