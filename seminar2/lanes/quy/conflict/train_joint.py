"""Train on SynthASpoof and NUAA together. Wraps seminar2/train_synthaspoof.py without editing it.

  python train_joint.py --nuaa-train DIR <every other flag goes to the shared script>

Half of the live and half of the spoof images of every batch come from NUAA's official TRAINING lists (sessions 01-02); the rest,
the losses, the number of steps and the evaluation are the shared script's. Batch order: [synth live, NUAA live, synth spoof,
NUAA spoof]. The threshold and the "best" checkpoint still come from the SynthASpoof dev split only.
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "capture"), str(HERE.parents[3])]
import framecache  # noqa: E402,F401
from seminar2 import train_synthaspoof as T  # noqa: E402


def nuaa(root, split):
    """[(path, label)] of the official list; label 1 = photo attack."""
    out = []
    for name, sub, lab in (("client", "ClientFace", 0), ("imposter", "ImposterFace", 1)):
        for ln in (Path(root) / f"{name}_{split}_face.txt").read_text(errors="ignore").splitlines():
            if ln.strip():
                p = Path(root) / sub / ln.split()[0].replace("\\", "/")
                if p.exists():
                    out.append((str(p), lab))
    return out


def rgb(path):
    return np.ascontiguousarray(cv2.imread(path)[..., ::-1])


def joint_sampler(base, items):
    ids = [[j for j, (_, lab) in enumerate(items) if lab == c] for c in (0, 1)]

    class Joint(base):
        """The shared sampler at half the batch size, topped up with NUAA; index len(records) + j is NUAA item j."""

        def __init__(self, records, batch_size, num_steps, seed=2022):
            super().__init__(records, batch_size // 2, num_steps, seed)
            self.n = len(records)

        def __iter__(self):
            rng = random.Random(self.seed + 7919)
            for b in super().__iter__():
                h = self.half
                real, fake = ([self.n + j for j in rng.choices(ids[c], k=h)] for c in (0, 1))
                yield b[:h] + real + b[h:] + fake
    return Joint


def main():
    argv = sys.argv[1:]
    i = argv.index("--nuaa-train")
    items = nuaa(argv[i + 1], "train")
    del argv[i:i + 2]
    n = [sum(lab == c for _, lab in items) for c in (0, 1)]
    assert min(n) > 1000, n
    print(f"[joint] NUAA training images: {n[0]} live, {n[1]} photo attack", flush=True)
    T.SpeciesBalancedBatchSampler = joint_sampler(T.SpeciesBalancedBatchSampler, items)
    get = T.SynthASpoofZipDataset.__getitem__

    def getitem(self, k):
        if k < len(self.records):
            return get(self, k)
        assert not self.return_metadata
        p, lab = items[k - len(self.records)]
        return self.transform(rgb(p)), lab
    T.SynthASpoofZipDataset.__getitem__ = getitem
    T.main(argv)


if __name__ == "__main__":
    main()
