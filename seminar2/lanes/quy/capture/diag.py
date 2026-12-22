"""Removal versus insertion of frequency bands, on models trained on SynthASpoof (rules: PREREG.md).

  python diag.py --unidefense-repo UNI --zip Z --boxes B --ckpt-root DIR --pretrained R18 --crossdata-root /kaggle/input \
      [--nuaa-dir N] --out OUT
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[3])]
import bands as B  # noqa: E402
from seminar2 import train_synthaspoof as T  # noqa: E402
from seminar2.data.synthaspoof import (  # noqa: E402
    SynthASpoofZipDataset, index_synthaspoof_zip, load_face_boxes, split_train_dev_test_by_identity)
from train_capture import jpeg  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VIDEO = ("mp4", "mov", "3gp", "avi")


def jpeg444(rgb, q):
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                                    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    assert ok
    return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])


class Collector(torch.nn.Module):
    """Stands in for a model inside the shared cross-domain evaluator, to get exactly its preprocessed faces."""

    def __init__(self):
        super().__init__()
        self.x = []

    def forward(self, x):
        self.x.append(x.cpu())
        return torch.randn(len(x), 2, device=x.device)


@torch.no_grad()
def margin(net, x, kind, bs=100):
    """logit(spoof) - logit(live)."""
    out = [T.forward_logits(net, x[i:i + bs].to(DEV).float(), kind).float() for i in range(0, len(x), bs)]
    out = torch.cat(out)
    return (out[:, 1] - out[:, 0]).cpu().numpy()


def stats(m, thr_m, m0=None):
    r = {"flagged": float((m >= thr_m).mean()), "margin": float(m.mean())}
    if m0 is not None:
        r["dmargin"] = float((m - m0).mean())
    return r


def removal(net, kind, x, y, thr_m, idx):
    """Balanced error at the fixed threshold and CE increase after deleting each band (Algorithm 1 on rings)."""
    m0 = margin(net, x, kind)
    ce = lambda m: np.logaddexp(0, np.where(y == 1, -m, m))
    err = lambda m: (float((m[y == 0] >= thr_m).mean()) + float((m[y == 1] < thr_m).mean())) / 2
    res = {"clean": {"balanced_error": err(m0), "auc": float(roc_auc_score(y, m0))}, "bands": []}
    for b in range(B.N_BANDS):
        m = margin(net, B.remove(x, idx, [b]), kind)
        res["bands"].append({"band": b, "d_error": err(m) - err(m0), "d_ce": float((ce(m) - ce(m0)).mean()),
                             "live_flagged": float((m[y == 0] >= thr_m).mean()), "spoof_missed": float((m[y == 1] < thr_m).mean())})
    return res


def insertion(net, kind, x, donor, mode, thr_m, idx, singles=True, cumulative=True):
    m0 = margin(net, x, kind)
    run = lambda sel: stats(margin(net, B.insert(x, donor, idx, sel, mode), kind), thr_m, m0)
    r = {"before": stats(m0, thr_m), "all_rings": run(B.RINGS), "all_bands": run(range(B.N_BANDS))}
    if singles:
        r["single"] = [run([b]) for b in range(B.N_BANDS)]
    if cumulative:
        r["rings_ge"] = {b: run(range(b, B.N_BANDS)) for b in B.RINGS}
        r["rings_le"] = {b: run(range(1, b + 1)) for b in B.RINGS}
    return r


def planted_control(live_loader, live_eval, pre, idx, rings, seed=0, steps=400, rms=0.03):
    """Positive control: the only cue is band noise planted in known rings of the 'spoof' half."""
    T.seed_everything(seed)
    net, meta = T.build_model_and_losses("erm", pretrained_path=Path(pre))
    net.to(DEV).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    n = 0
    while n < steps:
        for x, _ in live_loader:
            x = x.to(DEV)
            h = len(x) // 2
            x = torch.cat([x[:h], x[h:2 * h] + B.band_noise(x[h:2 * h].shape, idx, rings, rms)])
            y = torch.cat([torch.zeros(h), torch.ones(h)]).long().to(DEV)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(x), y).backward()
            opt.step()
            n += 1
            if n >= steps:
                break
    net.eval()
    g = torch.Generator(device=DEV).manual_seed(1)
    h = len(live_eval) // 2
    a, b = live_eval[:h], live_eval[h:2 * h]
    spoof = b + B.band_noise(b.shape, idx, rings, rms, g)
    donor = a + B.band_noise(a.shape, idx, rings, rms, g)
    x, y = torch.cat([a, spoof]), np.r_[np.zeros(h), np.ones(h)].astype(int)
    return {"planted_rings": rings, "removal": removal(net, "erm", x, y, 0.0, idx),
            "insertion": insertion(net, "erm", a, donor, "paired", 0.0, idx, cumulative=False)}


def main():
    ap = argparse.ArgumentParser()
    for f in ("--unidefense-repo", "--zip", "--boxes", "--ckpt-root", "--pretrained", "--crossdata-root", "--out"):
        ap.add_argument(f, required=True)
    ap.add_argument("--nuaa-dir")
    ap.add_argument("--n-per-group", type=int, default=200)
    ap.add_argument("--planted-steps", type=int, default=400)
    ap.add_argument("--crossdata-limit", type=int)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    T.seed_everything(2022)
    idx = B.band_index(256, DEV)
    N = a.n_per_group
    R = {"n_per_group": N, "models": {}, "planted": {}}
    save = lambda: (out / "diag.json").write_text(json.dumps(R, indent=1))

    recs, _ = index_synthaspoof_zip(a.zip)
    tr, _dv, te = split_train_dev_test_by_identity(recs, train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15, seed=2022)
    boxes = load_face_boxes(a.boxes)
    train_tf, eval_tf = T.build_transforms(image_size=256)

    def crops(rs):
        ds = SynthASpoofZipDataset(a.zip, rs, image_size=256, transform=lambda im: im, return_metadata=True, face_boxes=boxes,
                                   crop_scale=1.3, drop_missing_faces=True)
        return [np.ascontiguousarray(ds[i][0]) for i in range(len(ds))]

    rng = np.random.default_rng(2024)
    pick = lambda sp, n: [p for p in rng.permutation(np.array([r for r in te if r.species in sp], dtype=object))[:n]]
    live_recs = pick(["bonafide"], 2 * N)
    lc = crops(live_recs)
    spoof_c = [c for s in ("print", "replay_ipad", "replay_samsung", "replay_webcam") for c in crops(pick([s], N // 4))]
    st = lambda cs, f=lambda im: im: torch.stack([eval_tf(f(c)) for c in cs]).to(DEV)
    h = len(lc) // 2
    live, other_live, spoof = st(lc[:h]), st(lc[h:2 * h]), st(spoof_c)
    print("source", live.shape, other_live.shape, spoof.shape, flush=True)

    # real live faces, preprocessed by the shared evaluators
    real, meta_real = {}, {}
    col = Collector()
    cd = T.evaluate_crossdata_unidata_axon({"final": (col, 0.5)}, "erm", DEV, Path(a.crossdata_root), eval_tf,
                                           limit=a.crossdata_limit)
    groups = {"unidata_live_image": [], "unidata_live_video": []}
    for x, it in zip(col.x, cd["items"]):
        if it["type"] == "live":
            v = it["file"].lower().rsplit(".", 1)[-1] in VIDEO
            groups["unidata_live_video" if v else "unidata_live_image"].append(x)
    for k, v in groups.items():
        if v:
            real[k] = torch.cat(v).to(DEV)
            meta_real[k] = {"items": len(v), "faces": int(sum(len(t) for t in v))}
    if a.nuaa_dir:
        root = Path(a.nuaa_dir)
        ls = [ln.split()[0].replace("\\", "/") for ln in (root / "client_test_face.txt").read_text(errors="ignore").splitlines() if ln.strip()]
        fs = [root / "ClientFace" / f for f in rng.permutation(ls)[:N]]
        real["nuaa_live"] = torch.stack([eval_tf(np.ascontiguousarray(cv2.imread(str(f))[..., ::-1])) for f in fs]).to(DEV)
        meta_real["nuaa_live"] = {"items": len(fs), "faces": len(fs)}
    R["real_live"] = meta_real
    print("real live", meta_real, flush=True)

    # band energy of every group: descriptive, model free
    R["log10_band_energy"] = {k: torch.log10(B.band_energy(torch.fft.fft2(v), idx).mean(1)).mean(0).tolist()
                              for k, v in {"synth_live": live, "synth_spoof": spoof, **real}.items()}
    save()

    # positive controls first: the instrument has to find a shortcut whose place is known
    tl = [r for r in tr if r.species == "bonafide"]
    dl = torch.utils.data.DataLoader(SynthASpoofZipDataset(a.zip, tl, image_size=256, transform=train_tf, face_boxes=boxes,
                                                           crop_scale=1.3), batch_size=40, shuffle=True, num_workers=4, drop_last=True)
    ev = torch.cat([live, other_live])
    for name, rings in (("single_ring_10", [10]), ("redundant_rings_4_10", [4, 10])):
        R["planted"][name] = planted_control(dl, ev, a.pretrained, idx, rings, steps=a.planted_steps)
        p = R["planted"][name]
        print(name, "clean", p["removal"]["clean"], "removal", [round(b["d_error"], 2) for b in p["removal"]["bands"]],
              "insertion", [round(b["flagged"], 2) for b in p["insertion"]["single"]], flush=True)
        save()

    paired = {"jpeg95": st(lc[:h], lambda c: jpeg(c, 95)), "jpeg75": st(lc[:h], lambda c: jpeg(c, 75)),
              "jpeg75_444": st(lc[:h], lambda c: jpeg444(c, 75))}
    perm = lambda x: x[torch.from_numpy(rng.choice(len(x), h, replace=len(x) < h)).to(DEV)]
    donors = {"null_synth_live": other_live, "synth_spoof": perm(spoof), **{k: perm(v) for k, v in real.items()}}
    x_src, y_src = torch.cat([live, spoof]), np.r_[np.zeros(len(live)), np.ones(len(spoof))].astype(int)

    for ck in sorted(Path(a.ckpt_root).rglob("*_final_s*.pt")):
        name = ck.parent.name
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        net, meta = T.build_model_and_losses(blob["model_name"], unidefense_repo=Path(a.unidefense_repo))
        net.load_state_dict(blob["state_dict"])
        net.to(DEV).eval()
        kind = meta["kind"]
        if kind == "fsl_official":
            net.sim_per_sample = True      # same scores as the released code with batch size 1 (batch max = image max)
        thr = min(max(float(blob["dev_eer_threshold"]), 1e-12), 1 - 1e-7)
        tm = float(np.log(thr / (1 - thr)))
        M = {"dev_threshold": thr, "threshold_margin": tm}
        same = B.insert(live, live, idx, range(B.N_BANDS), "amplitude")
        M["anchor_identity_max_diff"] = float(np.abs(margin(net, same, kind) - margin(net, live, kind)).max())
        M["removal"] = removal(net, kind, x_src, y_src, tm, idx)
        M["paired"] = {d: insertion(net, kind, live, x, "paired", tm, idx) for d, x in paired.items()}
        M["codec_auc"] = {d: float(roc_auc_score(np.r_[np.zeros(h), np.ones(len(spoof))].astype(int),
                                                 np.r_[margin(net, paired[d], kind), margin(net, st(spoof_c, f), kind)]))
                          for d, f in (("jpeg95", lambda c: jpeg(c, 95)), ("jpeg75", lambda c: jpeg(c, 75)))}
        M["donor"] = {f"{d}|{mode}": insertion(net, kind, live, x, mode, tm, idx)
                      for d, x in donors.items() for mode in ("amplitude", "energy")}
        # rescue: give real live faces the band statistics of synthetic live faces
        M["rescue"] = {f"{d}|{mode}": insertion(net, kind, x, live[torch.arange(len(x)) % h], mode, tm, idx, cumulative=False)
                       for d, x in real.items() for mode in ("amplitude", "energy")}
        if kind == "fsl_official":         # does deleting any of the 8 DFM feature bands undo the codec error?
            head, dfm = net.attention_head, {}
            for k in [None] + list(range(8)):
                if k is not None:
                    disc = net.discs[k]

                    def masked(corr, feat, disc=disc):
                        F = torch.fft.fftshift(torch.fft.fft2(feat, norm="ortho"))
                        return head(corr, torch.fft.ifft2(torch.fft.ifftshift(F * disc), norm="ortho").real)
                    net.attention_head = masked
                dfm["none" if k is None else k + 1] = {
                    "live_clean": stats(margin(net, live, kind), tm), "live_jpeg75": stats(margin(net, paired["jpeg75"], kind), tm),
                    "spoof_clean": stats(margin(net, spoof, kind), tm),
                    **{g: stats(margin(net, x, kind), tm) for g, x in real.items()}}
            net.attention_head = head
            M["dfm_repair"] = dfm
        R["models"][name] = M
        save()
        fl = lambda r: [round(b["flagged"], 2) for b in r["single"]]
        print(name, "identity", M["anchor_identity_max_diff"], "clean", M["removal"]["clean"], "\n removal d_error",
              [round(b["d_error"], 2) for b in M["removal"]["bands"]], "\n jpeg75 all", M["paired"]["jpeg75"]["all_bands"], fl(M["paired"]["jpeg75"]),
              *[f"\n {k} all {v['all_rings']['flagged']:.2f} {fl(v)}" for k, v in M["donor"].items()], flush=True)
        del net
    R["elapsed_s"] = round(time.time() - t0, 1)
    save()


if __name__ == "__main__":
    main()
