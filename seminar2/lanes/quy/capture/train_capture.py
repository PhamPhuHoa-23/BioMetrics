"""Train one arm of the capture-chain study. Wraps seminar2/train_synthaspoof.py without editing it.

Extra flags (everything else goes to the shared script unchanged):
  --codec-aug P       each training crop, live or spoof, is JPEG re-encoded with probability P, quality uniform in 30..95
  --real-live P DIR   each live training image is replaced with probability P by a NUAA client training face (oracle anchor)
  --dfi MODE          Dynamic Frequency Insertion instead of DFM; MODE is amplitude or energy

DFI keeps DFM's recipe (applied to half of the steps, K = 3 random candidates, the candidate with the highest
classification loss in eval mode is kept per image) and changes the operation: a candidate does not delete a band, it
fills a random half of the rings with the band content of an image of the OTHER class, and the label stays. On
fsl_official DFM is switched off, so the only difference from the released model is masking versus insertion.
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[3])]
import bands as B  # noqa: E402
import framecache  # noqa: E402,F401
from seminar2 import train_synthaspoof as T  # noqa: E402

K = 3


def jpeg(rgb, q):
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    assert ok
    return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])


def pop(argv, flag, n):
    if flag not in argv:
        return None
    i = argv.index(flag)
    vals = argv[i + 1:i + 1 + n]
    del argv[i:i + 1 + n]
    return vals


def install_dfi(net, kind, mode):
    st = {"busy": False, "calls": 0, "applied": 0}

    def hook(module, args):
        if not module.training or st["busy"] or not torch.is_grad_enabled():
            return None
        st["calls"] += 1
        if np.random.rand() <= 0.5:
            return None
        st["applied"] += 1
        x = args[0]
        n, half = len(x), len(x) // 2          # the sampler yields [half live, half spoof]
        y = torch.cat([torch.zeros(half), torch.ones(n - half)]).long().to(x.device)
        idx = B.band_index(x.shape[-1], x.device)
        with torch.no_grad():
            donor = torch.cat([x[half:][torch.randperm(n - half, device=x.device)],
                               x[:half][torch.randperm(half, device=x.device)]])
            cands, losses = [], []
            st["busy"] = True
            module.eval()
            for _ in range(K):
                sel = torch.rand(n, B.N_BANDS, device=x.device) < 0.5
                sel[:, 0] = False              # brightness (DC) is never touched
                c = B.insert(x, donor, idx, sel, mode)
                cands.append(c)
                losses.append(Fn.cross_entropy(T.forward_logits(module, c, kind), y, reduction="none"))
            module.train()
            st["busy"] = False
            best = torch.stack(losses).argmax(0)
            out = torch.stack(cands)[best, torch.arange(n, device=x.device)]
        return (out,) + args[1:]

    net.register_forward_pre_hook(hook)
    return st


def main():
    argv = sys.argv[1:]
    codec = pop(argv, "--codec-aug", 1)
    real = pop(argv, "--real-live", 2)
    dfi = pop(argv, "--dfi", 1)
    states = []

    if codec:
        p = float(codec[0])
        base_tf = T.build_transforms

        def build_transforms(image_size=256):
            tr, ev = base_tf(image_size=image_size)
            return (lambda im: tr(jpeg(im, random.randint(30, 95)) if random.random() < p else im)), ev
        T.build_transforms = build_transforms

    if real:
        p_real, root = float(real[0]), Path(real[1])
        files = []
        for line in (root / "client_train_face.txt").read_text(errors="ignore").splitlines():
            if line.strip():
                f = root / "ClientFace" / line.split()[0].replace("\\", "/")
                if f.exists():
                    files.append(str(f))
        assert len(files) > 1000, len(files)
        print(f"[capture] real live pool: {len(files)} NUAA client training faces", flush=True)
        get = T.SynthASpoofZipDataset.__getitem__

        def getitem(self, i):
            if not self.return_metadata and self.records[i].label == 0 and random.random() < p_real:
                return self.transform(np.ascontiguousarray(cv2.imread(random.choice(files))[..., ::-1])), 0
            return get(self, i)
        T.SynthASpoofZipDataset.__getitem__ = getitem

    if dfi:
        assert dfi[0] in ("amplitude", "energy"), dfi
        build = T.build_model_and_losses

        def build_model(name, **kw):
            if name == "fsl_official":
                kw["disable_dfm"] = True
            net, meta = build(name, **kw)
            states.append(install_dfi(net, meta["kind"], dfi[0]))
            return net, meta
        T.build_model_and_losses = build_model

    print(f"[capture] codec={codec} real={real and real[0]} dfi={dfi}", flush=True)
    T.main(argv)
    if dfi:
        print(f"[capture] dfi steps applied {states[0]['applied']} of {states[0]['calls']}", flush=True)
        assert states[0]["applied"] > 0


if __name__ == "__main__":
    main()
