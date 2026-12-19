"""Inspect coverage of the original UniDefense DFM rings (Seminar 2 Q2 support)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
UNI = ROOT / "docs" / "UniDefense"
OUT = Path(__file__).resolve().parent / "dfm_coverage"


def main() -> None:
    rev = subprocess.run(["git", "-C", str(UNI), "rev-parse", "HEAD"], check=True,
                         capture_output=True, text=True).stdout.strip()
    if not rev.startswith("6213c4e"):
        raise RuntimeError(f"Expected UniDefense 6213c4e, got {rev}")
    spec = importlib.util.spec_from_file_location("unidefense_modules", UNI / "model" / "modules.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bands = np.stack([module.generate_disc(16, k).numpy() == 0 for k in range(1, 9)])
    if np.any(bands.sum(axis=0) > 1):
        raise RuntimeError("DFM rings overlap")
    covered = bands.any(axis=0)
    radius = np.abs(np.arange(16)[:, None] - 8) + np.abs(np.arange(16)[None, :] - 8)
    if not np.array_equal(covered, (radius >= 1) & (radius <= 8)):
        raise RuntimeError("Unexpected DFM ring geometry")
    result = {"source_commit": rev, "grid": [16, 16], "norms": list(range(1, 9)),
              "counts_per_ring": bands.sum(axis=(1, 2)).astype(int).tolist(),
              "covered": int(covered.sum()), "dc": int((radius == 0).sum()),
              "uncovered_outer": int((radius > 8).sum()), "total": int(radius.size)}
    OUT.mkdir(exist_ok=True)
    (OUT / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    ax.imshow(np.where(radius == 0, 2, covered.astype(int)), cmap=matplotlib.colors.ListedColormap(["#d9dde3", "#367ab2", "#eea13b"]), vmin=0, vmax=2)
    ax.set(xlabel="Column", ylabel="Row", title="Original DFM: covered frequency cells")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#367ab2", label="Masked by a ring"), Patch(color="#d9dde3", label="Outside rings"), Patch(color="#eea13b", label="DC")], loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8)
    fig.savefig(OUT / "coverage.png", dpi=200)
    plt.close(fig)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
