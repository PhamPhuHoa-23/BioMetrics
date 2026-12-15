"""Assemble the self-contained Kaggle kernel for the smoke run.

Embeds the patch, the synthetic-data generator and the cost script, so the
kernel needs no dataset upload. Usage:
  python build_kernel.py OUT_DIR [--owner daosyduyminh] [--slug biometrics-s2-smoke]
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "apply_compat.py": ROOT / "seminar2/patches/apply_compat.py",
    "make_synthetic_ocim.py": ROOT / "seminar2/data/make_synthetic_ocim.py",
    "fsl_cost.py": ROOT / "analysis/fsl_cost.py",
    "prepare_nuaa.py": ROOT / "seminar2/data/prepare_nuaa.py",
    "erm_resnet18.py": ROOT / "seminar2/baseline/erm_resnet18.py",
    "infer.py": ROOT / "seminar2/demo/infer.py",
    "web__server.py": ROOT / "seminar2/demo/web/server.py",
    "web__static__index.html": ROOT / "seminar2/demo/web/static/index.html",
    "web__static__style.css": ROOT / "seminar2/demo/web/static/style.css",
    "web__static__app.js": ROOT / "seminar2/demo/web/static/app.js",
}

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--owner", default="daosyduyminh")
ap.add_argument("--slug", default="biometrics-s2-smoke")
ap.add_argument("--nuaa", action="store_true", help="open-data track on NUAA; reads the Drive id from seminar2/data/.nuaa_drive_id (gitignored)")
ap.add_argument("--ckpt-dataset", help="private dataset owner/slug holding fsl_nuaa_best_s2022.bin (instead of the kernel output)")
ap.add_argument("--cpu", action="store_true", help="CPU kernel (no GPU quota)")
ap.add_argument("--crossdata", action="store_true", help="cross-dataset test on owner-published Kaggle samples (needs --ckpt-dataset)")
ap.add_argument("--webui-check", action="store_true", help="end-to-end check of the custom web demo (needs --ckpt-dataset)")
ap.add_argument("--demo-check", help="owner/slug of the NUAA kernel whose checkpoint is checked")
ap.add_argument("--protocol", choices=["M", "C", "I", "O"], help="full run on real data for this target domain")
ap.add_argument("--seed", type=int, default=2022)
ap.add_argument("--mc-steps", type=int, help="override K (mc_steps); the released config uses 3, the supplementary says 4")
ap.add_argument("--lambda-lf", type=float, help="NUAA: override lambda_lf (0 = ablation without the frequency-shortcut loss)")
ap.add_argument("--only-seed", type=int, help="NUAA: run one seed only (one kernel per run on the CPU pool)")
ap.add_argument("--only-model", choices=["fsl", "erm"], help="NUAA: run one model only")
ap.add_argument("--data", help="private Kaggle dataset owner/slug with the prepared OCIM root")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
bundle = {k: v.read_text(encoding="utf-8") for k, v in FILES.items()}
CROSS = ["tapakah68/anti-spoofing", "trainingdatapro/anti-spoofing-live", "tapakah68/monitors-replay-attacks-dataset",
         "axondata/liveness-detection-real-and-display-attacks-5k", "axondata/3d-mannequin-dataset-for-liveness-detection"]
if a.crossdata:
    body = (Path(__file__).parent / "crossdata_main.py").read_text(encoding="utf-8")
    head = ""
elif a.webui_check:
    nid = (ROOT / "seminar2/data/.nuaa_drive_id").read_text(encoding="utf-8").strip()
    body = (Path(__file__).parent / "webui_check_main.py").read_text(encoding="utf-8")
    head = f"NUAA_ID = {nid!r}\n"
elif a.demo_check:
    nid = (ROOT / "seminar2/data/.nuaa_drive_id").read_text(encoding="utf-8").strip()
    body = (Path(__file__).parent / "demo_check_main.py").read_text(encoding="utf-8")
    head = f"NUAA_ID = {nid!r}\n"
elif a.nuaa:
    nid = (ROOT / "seminar2/data/.nuaa_drive_id").read_text(encoding="utf-8").strip()
    body = (Path(__file__).parent / "nuaa_main.py").read_text(encoding="utf-8")
    head = f"NUAA_ID = {nid!r}\nONLY_SEED = {a.only_seed!r}\nONLY_MODEL = {a.only_model!r}\nCPU = {a.cpu!r}\nMC_STEPS = {a.mc_steps!r}\nSAVE_ALL = {bool(a.only_seed)!r}\nLAMBDA_LF = {a.lambda_lf!r}\n"
elif a.protocol:
    assert a.data, "--data is required with --protocol"
    body = (Path(__file__).parent / "full_main.py").read_text(encoding="utf-8")
    head = f"PROTOCOL = {a.protocol!r}\nDATA_SLUG = {a.data!r}\nMC_STEPS = {a.mc_steps!r}\nSEED_OVERRIDE = {a.seed!r}\n"
else:
    body = (Path(__file__).parent / "smoke_main.py").read_text(encoding="utf-8")
    head = ""
(out / "kernel.py").write_text(head + "BUNDLE = " + json.dumps(bundle) + "\n\n" + body, encoding="utf-8")
meta = {"id": f"{a.owner}/{a.slug}", "title": a.slug, "code_file": "kernel.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": not a.cpu, "enable_internet": True,
        "dataset_sources": [a.data] if a.protocol else ([a.ckpt_dataset] if a.ckpt_dataset else []) + (CROSS if a.crossdata else []), "competition_sources": [], "kernel_sources": [a.demo_check] if (a.demo_check and not a.ckpt_dataset) else []}
(out / "kernel-metadata.json").write_text(json.dumps(meta), encoding="utf-8")
print("built", out / "kernel.py", len((out / "kernel.py").read_text(encoding="utf-8")), "bytes")
