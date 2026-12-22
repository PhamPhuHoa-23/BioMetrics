"""Keep decoded evaluation frames on disk so that every run does not decode the same videos again. Lossless (.npy).

Importing this module replaces cv2.VideoCapture only when the cache folder exists (FRAME_CACHE, default /opt/b/frames).
  python framecache.py INPUT_ROOT     fill the cache in parallel, then compare it with a fresh decode of every 10th video
"""
import hashlib
import os
import sys

import cv2
import numpy as np

DIR = os.environ.get("FRAME_CACHE", "/opt/b/frames")
Real = cv2.VideoCapture


def store(f, a):
    tmp = f"{f}.{os.getpid()}.npy"
    np.save(tmp, a)
    os.replace(tmp, f)


class Cached:
    def __init__(self, path):
        self.path, self.real, self.pos = path, None, 0
        self.key = f"{DIR}/{hashlib.sha1(path.encode()).hexdigest()[:20]}"

    def _real(self):
        if self.real is None:
            self.real = Real(self.path)
        return self.real

    def get(self, prop):
        assert prop == cv2.CAP_PROP_FRAME_COUNT
        f = f"{self.key}_n.npy"
        if not os.path.exists(f):
            store(f, np.array(self._real().get(prop)))
        return float(np.load(f))

    def set(self, prop, idx):
        assert prop == cv2.CAP_PROP_POS_FRAMES
        self.pos = int(idx)
        return True

    def read(self):
        f = f"{self.key}_{self.pos}.npy"
        if not os.path.exists(f):
            r = self._real()
            r.set(cv2.CAP_PROP_POS_FRAMES, self.pos)
            ok, fr = r.read()
            store(f, fr if ok else np.empty(0, np.uint8))
        a = np.load(f)
        return (True, a) if a.size else (False, None)

    def release(self):
        if self.real is not None:
            self.real.release()


if os.path.isdir(DIR):
    cv2.VideoCapture = Cached


def frames(path, cls, k=8):
    c = cls(path)
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out = []
    for i in np.linspace(0, n - 1, k).astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        out.append(c.read())
    c.release()
    return out


def fill(path):
    return sum(ok for ok, _ in frames(path, Cached))


def same(path):
    a, b = frames(path, Real), frames(path, Cached)
    return all(x == y and (not x or np.array_equal(p, q)) for (x, p), (y, q) in zip(a, b))


if __name__ == "__main__":
    from multiprocessing import Pool
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from seminar2.train_synthaspoof import _collect_unidata_axon_items
    os.makedirs(DIR, exist_ok=True)
    v = sorted({x[0] for x in _collect_unidata_axon_items(Path(sys.argv[1])) if x[0].lower().endswith(("mp4", "mov", "3gp"))})
    cv2.setNumThreads(1)
    with Pool(8) as p:
        n = p.map(fill, v, chunksize=1)
        eq = p.map(same, v[::10], chunksize=1)
    print(f"{len(v)} videos, {sum(n)} frames; fresh decode identical for {sum(eq)}/{len(eq)} videos", flush=True)
    assert all(eq)
    print("CACHE_OK", flush=True)
