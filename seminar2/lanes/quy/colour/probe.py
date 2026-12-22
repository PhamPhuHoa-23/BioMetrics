"""Does the live/spoof decision follow the sharpness of colour relative to brightness? Rules: PREREG.md. Scoring only.

  python probe.py --unidefense-repo UNI --zip Z --boxes B --ckpt-root DIR --crossdata-root IN --nuaa-dir N --out OUT
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "capture"), str(HERE.parents[3])]
import bands as B  # noqa: E402

M = np.array([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])
MI = np.linalg.inv(M)
ycc = lambda im: im.astype(np.float64) @ M.T                       # full-range JPEG matrix, chroma centred at 0
rgb = lambda y: np.clip(np.rint(y @ MI.T), 0, 255).astype(np.uint8)


def half(ch):
    h, w = ch.shape[:2]
    return cv2.resize(cv2.resize(ch, (w // 2, h // 2), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)


def jpeg(im, q, s444=False):
    p = [cv2.IMWRITE_JPEG_QUALITY, q]
    if s444:
        p += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, buf = cv2.imencode(".jpg", im[..., ::-1], p)
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]


def mix(luma, chroma):
    return rgb(np.concatenate([luma[..., :1], chroma[..., 1:]], -1))


def noise(im, rng):
    r = (jpeg(im, 75).astype(np.float64) - im).reshape(-1, 3)
    return np.clip(np.rint(im + r[rng.permutation(len(r))].reshape(im.shape)), 0, 255).astype(np.uint8)


def tone(im, target):
    y = ycc(im)
    m, s = y.mean((0, 1)), y.std((0, 1))
    return rgb((y - m) / np.maximum(s, 1e-6) * target[1] + target[0])


def op_table(target):
    o = {"clean": lambda im, r: im,
         "ycc": lambda im, r: rgb(ycc(im)),
         "chroma_half": lambda im, r: mix(ycc(im), half(ycc(im))),
         "chroma_quarter": lambda im, r: mix(ycc(im), cv2.resize(cv2.resize(ycc(im), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA),
                                                                im.shape[1::-1], interpolation=cv2.INTER_CUBIC)),
         "luma_half": lambda im, r: mix(half(ycc(im)), ycc(im)),
         "both_half": lambda im, r: rgb(half(ycc(im))),
         "jpeg75": lambda im, r: jpeg(im, 75),
         "jpeg75_444": lambda im, r: jpeg(im, 75, True),
         "jpeg75_chroma": lambda im, r: mix(ycc(im), ycc(jpeg(im, 75))),
         "jpeg75_luma": lambda im, r: mix(ycc(jpeg(im, 75)), ycc(im)),
         "noise": noise,
         "chroma_shift1": lambda im, r: mix(ycc(im), np.roll(ycc(im), 1, 1)),
         "gray": lambda im, r: mix(ycc(im), np.zeros(im.shape))}
    for k, t in target.items():
        o[f"tone_{k}"] = lambda im, r, t=t: tone(im, t)
    return o


def ratio(ims, idx, lo=5):
    """log10 of chroma over luma energy in rings lo..16, one value per picture."""
    x = torch.from_numpy(np.stack([ycc(im) for im in ims])).permute(0, 3, 1, 2)
    e = B.band_energy(torch.fft.fft2(x), idx.cpu())[:, :, lo:]
    n = torch.bincount(idx.cpu().flatten(), minlength=B.N_BANDS)[lo:].double()
    e = (e * n).sum(-1)
    return torch.log10((e[:, 1] + e[:, 2]).clamp_min(1e-9) / e[:, 0].clamp_min(1e-9)).numpy()


def selftest():
    g = np.random.default_rng(0)
    base = cv2.GaussianBlur(g.integers(0, 256, (256, 256, 3)).astype(np.float32), (0, 0), 1.0)
    im = np.clip((base - 128) * 1.5 + 128, 60, 195).astype(np.uint8)
    o, y = op_table({"x": (np.array([120., 5., -3.]), np.array([20., 6., 6.]))}), ycc(im)
    d = lambda k, c: float(np.abs(ycc(o[k](im, g))[..., c] - y[..., c]).mean())
    assert np.abs(rgb(y).astype(int) - im).max() == 0
    for k in ("chroma_half", "jpeg75_chroma", "chroma_shift1", "gray"):
        assert d(k, 0) < 0.5 < d(k, 1), (k, d(k, 0), d(k, 1))      # brightness untouched, colour changed
    for k in ("luma_half", "jpeg75_luma"):
        assert d(k, 1) < 0.5 < d(k, 0), (k, d(k, 0), d(k, 1))
    r = lambda k: float(ratio([o[k](im, g)], B.band_index())[0])
    assert r("chroma_half") < r("clean") - 0.1 and r("luma_half") > r("clean") + 0.1
    t = ycc(o["tone_x"](im, g))
    assert np.abs(t.mean((0, 1)) - [120, 5, -3]).max() < 1
    a, b = (o[k](im, np.random.default_rng(1)).astype(float) - im for k in ("jpeg75", "noise"))
    assert abs(a.std() / b.std() - 1) < 0.05                        # same size of change, position destroyed
    print("probe checks pass")


def main():
    ap = argparse.ArgumentParser()
    for f in ("--unidefense-repo", "--zip", "--boxes", "--ckpt-root", "--crossdata-root", "--nuaa-dir", "--out"):
        ap.add_argument(f, required=True)
    ap.add_argument("--limit", type=int, help="smoke: pictures per group")
    a, _ = ap.parse_known_args()
    from diag import VIDEO, Collector, margin
    from seminar2 import train_synthaspoof as T
    from seminar2.data.synthaspoof import (SynthASpoofZipDataset, index_synthaspoof_zip, load_face_boxes,
                                           split_train_dev_test_by_identity)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs, _ = index_synthaspoof_zip(a.zip)
    _, _, te = split_train_dev_test_by_identity(recs, train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15, seed=2022)
    boxes = load_face_boxes(a.boxes)
    _, eval_tf = T.build_transforms(image_size=256)
    to_u8 = lambda x: np.rint((x.permute(0, 2, 3, 1).cpu().numpy() * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
    norm = lambda ims: torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float() / 127.5 - 1

    def synth(rs):
        ds = SynthASpoofZipDataset(a.zip, rs, image_size=256, transform=eval_tf, return_metadata=True, face_boxes=boxes, crop_scale=1.3,
                                   drop_missing_faces=True)
        return list(to_u8(torch.stack([ds[i][0] for i in range(len(ds))])))

    n = a.limit or 400
    live_recs = np.array([r for r in te if r.species == "bonafide"], dtype=object)
    G = {"synth_live": synth(list(np.random.default_rng(2024).permutation(live_recs)[400:400 + n]))}   # diag.py used the first 400
    rng = np.random.default_rng(7)
    G["synth_spoof"] = [im for s in ("print", "replay_ipad", "replay_samsung", "replay_webcam")
                        for im in synth(list(rng.permutation(np.array([r for r in te if r.species == s], dtype=object))[:n // 4]))]
    col = Collector()
    cd = T.evaluate_crossdata_unidata_axon({"final": (col, 0.5)}, "erm", dev, Path(a.crossdata_root), eval_tf, limit=a.limit)
    items = cd["items"]
    owner = np.concatenate([[i] * len(x) for i, x in enumerate(col.x)])
    G["real_domain"] = list(to_u8(torch.cat(col.x)))
    root = Path(a.nuaa_dir)
    ls = [ln.split()[0].replace("\\", "/") for ln in (root / "client_test_face.txt").read_text(errors="ignore").splitlines() if ln.strip()]
    G["nuaa_live"] = list(to_u8(torch.stack([eval_tf(np.ascontiguousarray(cv2.imread(str(root / "ClientFace" / f))[..., ::-1]))
                                             for f in rng.permutation(ls)[:min(200, n)]])))
    is_live = np.array([it["type"] == "live" for it in items])
    fmt = np.array(["video" if it["file"].lower().rsplit(".", 1)[-1] in VIDEO else "image" for it in items])
    stat = lambda ims: (np.mean([ycc(i).mean((0, 1)) for i in ims], 0), np.mean([ycc(i).std((0, 1)) for i in ims], 0))
    rl = [im for im, o in zip(G["real_domain"], owner) if is_live[o]]
    ops = op_table({"real": stat(rl), "synth": stat(G["synth_live"]), "spoof": stat(G["synth_spoof"])})
    idx = B.band_index()
    per_item = lambda v: np.array([v[owner == i].mean() for i in range(len(items))])
    R = {"n": {k: len(v) for k, v in G.items()}, "items": [{k: it[k] for k in ("file", "type", "source", "id")} for it in items],
         "fmt": fmt.tolist(), "ratio": {k: ratio(v, idx).tolist() for k, v in G.items()}, "runs": {}}
    R["item_ratio"] = per_item(np.array(R["ratio"]["real_domain"])).tolist()
    X = {}
    for name, f in ops.items():
        r = np.random.default_rng(11)
        X[name] = {g: norm([f(im, r) for im in v]) for g, v in G.items()}
        print("op", name, flush=True)
    for ck in sorted(Path(a.ckpt_root).rglob("*_final_s*.pt")):
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        run = f"{blob['model_name']}_s{blob['seed']}"
        net, meta = T.build_model_and_losses(blob["model_name"], unidefense_repo=Path(a.unidefense_repo))
        net.load_state_dict(blob["state_dict"])
        net.to(dev).eval()
        if meta["kind"] == "fsl_official":
            net.sim_per_sample = True                               # same scores as the released code at batch size 1
        thr = min(max(float(blob["dev_eer_threshold"]), 1e-12), 1 - 1e-7)
        tm = float(np.log(thr / (1 - thr)))
        R["runs"][run] = {}
        for name in ops:
            m = {g: margin(net, x, meta["kind"]) for g, x in X[name].items()}
            p = per_item(1 / (1 + np.exp(-m["real_domain"].astype(np.float64))))          # item score = mean frame probability
            im = np.log(np.clip(p, 1e-12, 1 - 1e-7) / (1 - np.clip(p, 1e-12, 1 - 1e-7)))
            R["runs"][run][name] = {
                "synth_live_flagged": float((m["synth_live"] >= tm).mean()), "synth_spoof_missed": float((m["synth_spoof"] < tm).mean()),
                "synth_auc": float(roc_auc_score(np.r_[np.zeros(len(m["synth_live"])), np.ones(len(m["synth_spoof"]))],
                                                 np.r_[m["synth_live"], m["synth_spoof"]])),
                "real_live_flagged": float((im[is_live] >= tm).mean()),
                "real_live_video_flagged": float((im[is_live & (fmt == "video")] >= tm).mean()) if (is_live & (fmt == "video")).any() else None,
                "real_attack_missed": float((im[~is_live] < tm).mean()), "real_auc": float(roc_auc_score(~is_live, im)),
                "nuaa_live_flagged": float((m["nuaa_live"] >= tm).mean()), "item_margin": (im - tm).tolist()}
        json.dump(R, open(out / "probe.json", "w"))
        print(run, {k: (round(v["synth_live_flagged"], 2), round(v["real_live_flagged"], 2), round(v["real_auc"], 2)) for k, v in R["runs"][run].items()}, flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    selftest() if len(sys.argv) == 1 else main()
