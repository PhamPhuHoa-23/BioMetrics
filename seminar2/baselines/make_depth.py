"""Pseudo-depth maps (default: dense 3D face fitting, the same kind of source as PRNet; --method midas is the fallback) for the methods that train a depth head (MADDG, RFM, SSAN, ANRL, CDCN and the re-implemented D2AM / AMEL / NAS-FAS).
The original papers get the live-face depth from PRNet (3D face reconstruction) and use an all-zero map for attacks. PRNet needs an old TensorFlow stack and its weights are not scriptable, so here the live-face
depth comes from 3DDFA-V2 (cleardusk, PyTorch, weights in the repo): it fits a 3D morphable face model to the crop, the dense vertices' z is z-buffered onto a 32x32 grid and min-max normalised per face.
Same kind of source as PRNet (3D face fit) but a different network. --method midas is a weaker fallback (monocular depth, gives a smooth dome).
This is a DEVIATION from the original recipe and has to be said so in the report. Spoof faces are zero maps at training time (the methods zero them by label), but the file stores a
map for every face so the order matches load_faces(): depth uint8 [N,32,32].
Run once (a few minutes on a GPU, ~15 min on CPU for 13.8k faces), then share depth.npz inside the team like the face data (it is derived from faces: keep it PRIVATE, never commit).
  python make_depth.py --faces ext.npz,ext2.npz --out depth.npz            (needs the cached MiDaS repo+weights or internet)
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fasbench as fb

ap = argparse.ArgumentParser()
ap.add_argument("--faces", required=True)
ap.add_argument("--out", default="depth.npz")
ap.add_argument("--midas-repo", default="", help="local clone of intel-isl/MiDaS (default: torch hub cache, else downloaded)")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--method", default="3ddfa", choices=["3ddfa", "midas"], help="3ddfa = fit a 3D morphable face (3DDFA-V2, PyTorch) and rasterise its z; midas = monocular depth")
ap.add_argument("--tddfa-repo", default="", help="clone of cleardusk/3DDFA_V2 (default: repos/3DDFA_V2)")
ap.add_argument("--limit", type=int, default=0, help="only the first N faces (smoke test)")
args = ap.parse_args()

d = fb.load_faces(args.faces)
x = d["x"]; n = len(x) if not args.limit else args.limit
if args.method == "3ddfa":
    import yaml, cv2, os
    here = Path(__file__).resolve().parent
    tr = Path(args.tddfa_repo or here / "repos" / "3DDFA_V2")
    sys.path.insert(0, str(tr)); os.chdir(tr)
    from TDDFA import TDDFA
    from utils.tddfa_util import _parse_param
    cfg = yaml.load(open(tr / "configs/mb1_120x120.yml"), Loader=yaml.SafeLoader)
    tddfa = TDDFA(gpu_mode=args.device.startswith("cuda"), **cfg)
    bfm = tddfa.bfm
    out = np.zeros((n, 32, 32), np.uint8)
    t0 = time.time()
    for i in range(n):
        img = cv2.resize(x[i], (120, 120), interpolation=cv2.INTER_AREA)         # the stored crop IS the face box: no detector needed
        inp = tddfa.transform(img).unsqueeze(0)
        if tddfa.gpu_mode:
            inp = inp.cuda()
        param = tddfa.model(inp).squeeze().cpu().numpy().flatten().astype(np.float32) * tddfa.param_std + tddfa.param_mean
        R, off, a_s, a_e = _parse_param(param)
        v = R @ (bfm.u + bfm.w_shp @ a_s + bfm.w_exp @ a_e).reshape(3, -1, order="F") + off   # dense vertices, 120x120 frame (y down after flip below)
        px = np.clip((v[0] / 120 * 32).astype(int), 0, 31); py = np.clip(((120 - v[1]) / 120 * 32).astype(int), 0, 31)
        z = np.full((32, 32), -1e9, np.float32)
        np.maximum.at(z, (py, px), v[2])                                         # z-buffer: nearest surface point per pixel
        m = z > -1e8
        if m.sum() > 10:
            lo, hi = z[m].min(), z[m].max()
            z = np.where(m, (z - lo) / (hi - lo + 1e-6), 0.0)
            z = cv2.morphologyEx(z, cv2.MORPH_CLOSE, np.ones((2, 2), np.float32))  # close 1-pixel holes between splatted vertices
        else:
            z = np.zeros((32, 32), np.float32)
        out[i] = np.clip(z * 255, 0, 255).astype(np.uint8)
        if i % 500 == 0:
            print(f"{i}/{n}  {(time.time()-t0)/60:.1f} min", flush=True)
    os.chdir(here)
    np.savez_compressed(args.out, depth=out)
    print("saved", args.out, out.shape, "mean", out.mean()); sys.exit(0)
repo = args.midas_repo or str(Path.home() / ".cache/torch/hub/intel-isl_MiDaS_master")
if Path(repo).exists():
    midas = torch.hub.load(repo, "MiDaS_small", source="local", trust_repo=True)
else:
    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
midas.to(args.device).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=args.device).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=args.device).view(1, 3, 1, 1)
# soft elliptical face mask: the crops are tight around the face, background corners carry no relief
yy, xx = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")
mask = (1 - ((xx / 0.95) ** 2 + (yy / 1.05) ** 2)).clamp(0, 1).sqrt().to(args.device)
out = np.zeros((n, 32, 32), np.uint8)
t0 = time.time()
with torch.no_grad():
    for i in range(0, n, args.batch):
        b = torch.from_numpy(np.ascontiguousarray(x[i:min(i + args.batch, n)])).to(args.device).permute(0, 3, 1, 2).float() / 255.0
        b = F.interpolate(b, size=(256, 256), mode="bilinear", align_corners=False)
        inv = midas((b - mean) / std).unsqueeze(1)                       # relative inverse depth: larger = closer to the camera
        inv = F.interpolate(inv, size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
        lo = inv.flatten(1).min(1)[0].view(-1, 1, 1); hi = inv.flatten(1).max(1)[0].view(-1, 1, 1)
        m = ((inv - lo) / (hi - lo + 1e-6)) * mask
        out[i:i + len(b)] = (m * 255).round().byte().cpu().numpy()
        if (i // args.batch) % 20 == 0:
            print(f"{i}/{n}  {(time.time()-t0)/60:.1f} min", flush=True)
np.savez_compressed(args.out, depth=out)
print("saved", args.out, out.shape, "mean", out.mean())
