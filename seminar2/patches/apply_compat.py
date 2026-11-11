"""Minimal patches that let the official UniDefense code (commit 6213c4e) train the
WACV 2025 FSL model on OCIM with a current PyTorch.

Each patch states why it is needed. The patch is idempotent and fails loudly if
the upstream text is not found exactly once, so it never edits the wrong line.

Usage: python apply_compat.py /path/to/UniDefense [--only 2,3]
"""
import sys
from pathlib import Path

PATCHES = [
    # 1. The OCIM engine always calls train_unidefense_model, which requires
    #    loss_dict['factorization'] (absent in FSL) and calls the model without
    #    sum_real/sum_fake (required by FSL.forward). The released code already
    #    contains train_fsl_model, but nothing calls it. Route FSL to it.
    ("engine/ocim_engine.py",
     "out_dict = self.train_unidefense_model(",
     "out_dict = (self.train_fsl_model if self.model_name == \"FSL\" else self.train_unidefense_model)("),
    # 2. DataLoader iterators lost the Python-2 style .next() method in recent
    #    PyTorch; use the builtin next().
    ("engine/ocim_engine.py",
     "path, tgt = self.train_iters[domain_idx].next()",
     "path, tgt = next(self.train_iters[domain_idx])"),
    # 3. torch.distributed.launch is deprecated; torchrun passes the rank through
    #    the LOCAL_RANK environment variable instead of --local_rank.
    ("main.py",
     "                        default=0,\n                        help=\"Specified the node rank",
     "                        default=int(os.environ.get(\"LOCAL_RANK\", 0)),\n                        help=\"Specified the node rank"),
    # 4. Kaggle mounts datasets read-only; lmdb.open without lock=False tries to create a lock file there.
    #    Two identical calls in the file, both patched.
    ("dataset/abstract_dataset.py",
     "readonly=True, max_readers=512)",
     "readonly=True, lock=False, max_readers=512)", 2),
]


def main(repo, only=None):
    repo = Path(repo)
    for i, entry in enumerate(PATCHES, 1):
        rel, old, new = entry[:3]
        want = entry[3] if len(entry) > 3 else 1
        if only and i not in only:
            continue
        p = repo / rel
        s = p.read_text()
        if new in s:
            print(f"already patched: {rel}: {new[:60]}")
            continue
        n = s.count(old)
        if n != want:
            sys.exit(f"PATCH FAILED {rel}: expected {want} match(es), found {n}: {old[:60]!r}")
        p.write_text(s.replace(old, new))
        print(f"patched: {rel}: {old[:60]!r}")


if __name__ == "__main__":
    only = None
    if "--only" in sys.argv:
        only = {int(x) for x in sys.argv[sys.argv.index("--only") + 1].split(",")}
    main(sys.argv[1], only)
