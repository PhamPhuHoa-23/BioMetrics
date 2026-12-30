"""Multi-source, leave-one-dataset-out training (PREREG_multi.md). Resumes: a job with a score file is skipped.
python multi_source.py --work <dir> --faces ext.npz --code <dir with UD_V0, UD_V22> --siw <FAS_data> [--steps 2000] [--smoke]"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import lmdb
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "local"))
from run_siw_types import ENV  # noqa: E402

TARGETS = ("msu", "casia", "oulu", "nuaa")
LETTER = {"siw": "S", "msu": "M", "casia": "C", "oulu": "O", "nuaa": "I"}
ROOT_NAME = {"siw": "SiW-train", "msu": "msu", "casia": "casia", "oulu": "oulu", "nuaa": "nuaa"}


def load_faces(spec):
    """One .npz, or several joined by commas (their faces are concatenated; same keys)."""
    parts = [np.load(f, allow_pickle=True) for f in str(spec).split(",")]
    if len(parts) == 1:
        return parts[0]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("x", "video", "label", "source")}


def is_val(video, frac):
    """Fixed hold-out of whole videos (same rule in training and in analysis): crc32 of the video name."""
    import zlib
    return frac > 0 and zlib.crc32(str(video).encode()) % 1000 < int(frac * 1000)


def build_data(root, faces, siw, val_frac=0.0):
    """One lmdb + list pair per source under <root>; the SiW lmdb is linked, not copied."""
    if siw is None and all((root / n / "lists").exists() for n in TARGETS):
        return   # already built: do not load the faces again
    d = load_faces(faces)
    x, video, label, source = d["x"], d["video"].astype(str), d["label"], d["source"].astype(str)
    for name in TARGETS:
        if (root / name / "lists").exists():
            continue
        idx = np.where(source == name)[0]
        jpgs = [cv2.imencode(".jpg", cv2.cvtColor(x[i], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for i in idx]
        (root / "lmdb" / name).mkdir(parents=True, exist_ok=True)
        env = lmdb.open(str(root / "lmdb" / name), map_size=int(sum(map(len, jpgs)) * 1.5) + 20_000_000)
        lists = {"real": [], "fake": []}
        seen = {}
        with env.begin(write=True) as txn:
            for i, jpg in zip(idx, jpgs):
                v = video[i]
                seen[v] = seen.get(v, -1) + 1
                path = f"{v}/{seen[v]}.jpg"   # the folder of a path is the video
                txn.put(path.replace(".jpg", "_crop.jpg").encode(), jpg)
                if is_val(v, val_frac):
                    continue   # held-out video: stored in the lmdb, not in the training list
                lists["real" if label[i] == 1 else "fake"].append(f"{path} {0 if label[i] == 1 else 1} 0 0 256 256")
        env.close()
        (root / name / "lists").mkdir(parents=True)
        for kind, lines in lists.items():
            torch.save(lines, root / name / "lists" / f"{kind}_5points.pickle")
        print(name, {k: len(v) for k, v in lists.items()}, flush=True)
    if siw is not None and not (root / "SiW-train" / "lists").exists():
        import _winapi
        src = siw / "Siw-MV2_shared" / "lmdb" / "SiW-train"
        (root / "lmdb").mkdir(parents=True, exist_ok=True)
        _winapi.CreateJunction(str(src), str(root / "lmdb" / "SiW-train"))
        env = lmdb.open(str(src), readonly=True, lock=False)
        lists = {"real": [], "fake": []}
        with env.begin() as txn:
            for k, v in txn.cursor():
                path = k.decode().replace("_crop.jpg", ".jpg")
                parts = path.split("/")
                spoof = len(parts) > 2 and parts[1] == "Spoof"
                h, w = cv2.imdecode(np.frombuffer(v, np.uint8), cv2.IMREAD_COLOR).shape[:2]
                lists["fake" if spoof else "real"].append(f"{path} {int(spoof)} 0 0 {w} {h}")
        env.close()
        (root / "SiW-train" / "lists").mkdir(parents=True)
        for kind, lines in lists.items():
            torch.save(sorted(lines), root / "SiW-train" / "lists" / f"{kind}_5points.pickle")
        print("siw", {k: len(v) for k, v in lists.items()}, flush=True)


def write_configs(code, root, run_id, target, steps, seed, use_siw=True):
    p = code / "dataset" / "ocim.py"
    s = p.read_text(encoding="utf-8")
    old = 'DATASET = ["O", "C", "I", "M"]'
    assert s.count(old) == 1
    p.write_text(s.replace(old, 'DATASET = ["O", "C", "I", "M", "S"]'), encoding="utf-8")
    train = [LETTER[n] for n in (("siw",) if use_siw else ()) + TARGETS if n != target]
    d = (code / "config_template/ocim/data_m.yml").read_text(encoding="utf-8")
    d = d.replace("root: /path/to/data", f"root: {root.as_posix()}")
    for n, letter in LETTER.items():
        if letter != "S":
            d = re.sub(rf"{letter}_root: .*", f"{letter}_root: {ROOT_NAME[n]}", d)
    d = d.replace("use_lmdb: True", "S_root: SiW-train\nuse_lmdb: True")
    d = re.sub(r"train_dataset: \[.*?\]", f"train_dataset: [{', '.join(train)}]", d)
    d = re.sub(r"dev_dataset: \[.*?\]", f"dev_dataset: [{LETTER[target]}]", d)
    d = re.sub(r"test_dataset: \[.*?\]", f"test_dataset: [{LETTER[target]}]", d)
    d = re.sub(r"num_steps: \d+", f"num_steps: {steps}", d)
    d = re.sub(r"val_steps: \d+", f"val_steps: {steps}", d)
    (code / "config/ocim").mkdir(parents=True, exist_ok=True)
    (code / "config/ocim/data_pilot.yml").write_text(d, encoding="utf-8")
    m = (code / "config_template/ocim/model_fsl.yml").read_text(encoding="utf-8")
    m = m.replace("backend: nccl", "backend: gloo")
    m = re.sub(r'file: ".*?"', 'file: "./config/ocim/data_pilot.yml"', m)
    m = re.sub(r"id: \S+", f"id: {run_id}", m)
    m = m.replace("  train_batch_size: 10\n", "  train_batch_size: 5\n  num_workers: 0\n")
    (code / "config/ocim/model_pilot.yml").write_text(m, encoding="utf-8")
    for f in ("dataset/ocim.py", "dataset/abstract_dataset.py"):
        q = code / f
        q.write_text(re.sub(r"seed=\d+", f"seed={seed}", q.read_text(encoding="utf-8")), encoding="utf-8")


def score(code, ckpt, faces, out, bn_out="", shrink_out=""):
    import eval_frames as ef
    d = load_faces(faces)
    m = ef.infer.load(code, ckpt, "cuda")
    np.savez(out, score=ef.scores(m, d["x"], "cuda"))
    lams = {}
    if bn_out:
        lams[1.0] = bn_out
    if shrink_out:
        lams[0.5] = shrink_out
    if lams:
        res = bn_scores(m, d["x"], d["source"].astype(str), sorted(lams))
        for lam, path in lams.items():
            np.savez(path, score=res[lam])


@torch.no_grad()
def bn_scores(m, x, frame_source, lams=(1.0,)):
    """BN statistics re-estimated on the unlabeled faces of each source, blended with the training statistics:
    stat = (1 - lam) * train + lam * source (PREREG_final_improve.md for lam = 1, PREREG_shrink.md for lam = 0.5)."""
    import eval_frames as ef
    to_input = lambda u8: torch.from_numpy(u8.copy()).float().div(255.0).sub(0.5).div(0.5).permute(0, 3, 1, 2)
    state = {k: v.clone() for k, v in m.state_dict().items()}
    bns = [b for b in m.modules() if isinstance(b, torch.nn.modules.batchnorm._BatchNorm)]
    out = {lam: np.zeros(len(x), np.float32) for lam in lams}
    for s in np.unique(frame_source):
        m.load_state_dict(state)
        idx = np.where(frame_source == s)[0]
        orig = [(b.running_mean.clone(), b.running_var.clone()) for b in bns]
        for b in bns:
            b.reset_running_stats(); b.momentum = None; b.train()
        order = np.random.RandomState(0).permutation(idx)
        for part in np.array_split(order, max(1, len(order) // 64)):
            m(to_input(x[part]).to("cuda"))
        m.eval()
        new = [(b.running_mean.clone(), b.running_var.clone()) for b in bns]
        for lam in lams:
            for b, (mu0, v0), (mu1, v1) in zip(bns, orig, new):
                mu = (1 - lam) * mu0 + lam * mu1
                b.running_mean.copy_(mu)
                b.running_var.copy_((1 - lam) * (v0 + mu0 ** 2) + lam * (v1 + mu1 ** 2) - mu ** 2)
            out[lam][idx] = ef.scores(m, x[idx], "cuda")
    return out


def main(a):
    work = Path(a.work).resolve()
    root = work / "Siw-MV2_multi"   # "Siw-MV2" in the path selects the loader's crop-key rule
    for n in ("jobs", "logs", "ck", a.score_dir) + ((a.bn_dir,) if a.bn_dir else ()) + ((a.shrink_dir,) if a.shrink_dir else ()):
        (work / n).mkdir(parents=True, exist_ok=True)
    build_data(root, a.faces, None if a.no_siw else Path(a.siw), a.val_frac)
    seeds = (2022,) if a.smoke else tuple(a.seeds)
    targets = TARGETS[:1] if a.smoke else (tuple(a.targets) if a.targets else TARGETS)
    t0, failed = time.time(), []
    for seed in seeds:
        for target in targets:
            for v in a.arms:
                rid = f"{v}_{target}_s{seed}"
                out = work / a.score_dir / f"{rid}.npz"
                bn_out = work / a.bn_dir / f"{rid}.npz" if a.bn_dir else None
                sh_out = work / a.shrink_dir / f"{rid}.npz" if a.shrink_dir else None
                if out.exists():
                    continue
                env = {**os.environ, **ENV, "PYTHONHASHSEED": str(seed)}
                ck = work / "ck" / f"{rid}.bin"
                t = time.time()
                for attempt in range(2):
                    if ck.exists():
                        break
                    jd = work / "jobs" / f"{rid}_{int(time.time())}"
                    shutil.copytree(Path(a.code) / f"UD_{v}", jd, ignore=shutil.ignore_patterns("runs", "__pycache__"))
                    src_code = Path(a.code) / f"UD_{v}"
                    if not (jd / "config_template" / "ocim" / "data_m.yml").exists():   # copy came out without the templates: take them from the source, or say what is there
                        if (src_code / "config_template" / "ocim" / "data_m.yml").exists():
                            shutil.copytree(src_code / "config_template", jd / "config_template", dirs_exist_ok=True)
                        else:
                            raise SystemExit(f"config_template missing in {src_code}: source has {sorted(os.listdir(src_code)) if src_code.exists() else 'NO SUCH DIR'}; job dir has {sorted(os.listdir(jd))}")
                    write_configs(jd, root, rid, target, a.steps, seed, not a.no_siw)
                    with open(work / "logs" / f"{rid}.txt", "w") as log:
                        rc = subprocess.run([sys.executable, "-X", "faulthandler", "main.py", "--config", "config/ocim/model_pilot.yml",
                                             "--engine", "OCIM", "--offline"], cwd=jd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                    latest = jd / "runs" / "FSL" / rid / "latest_model.bin"
                    if rc == 0 and latest.exists():
                        shutil.move(latest, ck)
                        shutil.rmtree(jd, ignore_errors=True)   # this script's own temporary copy of the code
                    else:
                        print(rid, "train rc", rc, (work / "logs" / f"{rid}.txt").read_text(errors="replace")[-1500:], flush=True)
                if ck.exists():
                    subprocess.run([sys.executable, __file__, "--score", str(Path(a.code) / f"UD_{v}"), str(ck), a.faces, str(out), str(bn_out) if bn_out else "", str(sh_out) if sh_out else ""], env=env)
                if not out.exists() or (bn_out and not bn_out.exists()) or (sh_out and not sh_out.exists()):
                    failed.append(rid)
                elif a.drop_ckpt:
                    ck.unlink(missing_ok=True)   # written by this script a few lines above
                print(rid, "min %.1f" % ((time.time() - t) / 60), "elapsed %.2fh" % ((time.time() - t0) / 3600),
                      "free GB %.1f" % (shutil.disk_usage(work).free / 1e9), flush=True)
                if shutil.disk_usage(work).free < 1.0e9:
                    raise SystemExit("disk almost full, stopping")
    print("DONE failed", failed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--score"]:
        score(*sys.argv[2:8])
    else:
        ap = argparse.ArgumentParser()
        for n in ("work", "faces", "code", "siw"):
            ap.add_argument(f"--{n}", required=True)
        ap.add_argument("--steps", type=int, default=2000)
        ap.add_argument("--smoke", action="store_true")
        ap.add_argument("--seeds", type=int, nargs="+", default=[2022, 2023, 2024])
        ap.add_argument("--drop-ckpt", action="store_true")
        ap.add_argument("--val-frac", type=float, default=0.0, help="fraction of videos of every source held out of training (threshold selection)")
        ap.add_argument("--arms", nargs="+", default=["V0", "V22"])
        ap.add_argument("--targets", nargs="+", default=[])
        ap.add_argument("--no-siw", action="store_true", help="paper protocol: train on the other three sources only")
        ap.add_argument("--score-dir", default="scores")
        ap.add_argument("--bn-dir", default="")
        ap.add_argument("--shrink-dir", default="")
        main(ap.parse_args())
