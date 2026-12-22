"""Q2: which frequency cells can the DFM masks of the original code ever hide?

Runs the original `generate_disc` from docs/UniDefense/model/modules.py (commit 6213c4e) unchanged: its source is
read with `ast` and executed with a small numpy stand-in for the two torch calls it makes (`torch.ones`, item
assignment), so the masks are those of the released code, without installing torch. The script also checks in
model/fsl.py that the model builds its masks as `generate_disc(16, i)` for i in 1..8, applies DFM when
`np.random.rand() > 0.5`, and that `mc_steps` defaults to 3; it stops if any of these is not found.

How DFM uses the masks (model/fsl.py, FSL.forward and FSL.mc_mask): the 16x16 feature map is moved to the
frequency domain with fft2 + fftshift, so the zero frequency sits at index (8, 8). Mask i zeroes the cells at L1
distance exactly i from that centre (a diamond ring). On a training step DFM is on with probability 0.5; it then
draws 3 of the 8 rings and, for each image, keeps the ring that raises that image's loss most. So one image has
at most one ring hidden per step.

  python dfm_coverage.py --out-dir q2
Output: q2/dfm_coverage.json, q2/dfm_coverage.png
"""
import argparse
import ast
import json
import os
import re
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
UD = os.path.join(REPO, "docs", "UniDefense")


def load_generate_disc():
    src = open(os.path.join(UD, "model", "modules.py")).read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "generate_disc")
    code = ast.get_source_segment(src, node)
    torch_stub = types.SimpleNamespace(ones=lambda *s: np.ones(s, dtype=np.float32))
    ns = {"torch": torch_stub, "np": np}
    exec(code, ns)
    return ns["generate_disc"], code


def check_fsl():
    src = open(os.path.join(UD, "model", "fsl.py")).read()
    checks = {
        "rings 1..8 of a 16x16 grid": re.search(r"for i in range\(1, 9\):\s*\n\s*disc = generate_disc\(16, i\)", src),
        "DFM on with probability 0.5": re.search(r"if np\.random\.rand\(\) > 0\.5:", src),
        "mc_steps default 3": re.search(r"mc_steps: int = 3", src),
        "3 rings drawn without replacement": re.search(r"np\.random\.choice\(self\.discs\.shape\[0\], self\.mc_steps, replace=False\)", src),
        "fftshift before masking": re.search(r"ext_freq = torch\.fft\.fftshift\(ext_freq\)", src),
        "one ring per image (argmax of loss)": re.search(r"chosen_idx = torch\.argmax\(cls_loss_candidates, dim=0\)", src),
    }
    missing = [k for k, v in checks.items() if not v]
    if missing:
        raise SystemExit(f"model/fsl.py does not match what this script assumes: {missing}")
    return {k: src[:v.start()].count("\n") + 1 for k, v in checks.items()}


def main(out_dir):
    gen, code = load_generate_disc()
    fsl_lines = check_fsl()
    S, C = 16, 16 // 2
    masks = np.stack([gen(S, i) for i in range(1, 9)])  # 1 = kept, 0 = hidden
    hidden = masks == 0
    ring_of = np.zeros((S, S), dtype=int)  # 0 = never hidden
    for k in range(8):
        ring_of[hidden[k]] = k + 1
    ii, jj = np.meshgrid(np.arange(S) - C, np.arange(S) - C, indexing="ij")  # frequency index, -8..7
    l1 = np.abs(ii) + np.abs(jj)
    covered = hidden.any(0)
    assert (hidden.sum(0) <= 1).all(), "rings overlap"

    per_ring = {str(k + 1): int(hidden[k].sum()) for k in range(8)}
    full_ring = {str(d): 4 * d for d in range(1, 9)}
    p_on, k_draw = 0.5, 3
    R = {
        "source": {"generate_disc": "docs/UniDefense/model/modules.py", "commit": "6213c4e",
                   "fsl_py_lines": fsl_lines},
        "grid": "16x16 after fftshift, zero frequency at index (8, 8), frequency index -8..7 on each axis",
        "cells_total": S * S,
        "cells_per_ring": per_ring,
        "cells_per_ring_if_not_clipped": full_ring,
        "cells_covered_by_some_ring": int(covered.sum()),
        "cells_never_hidden": int((~covered).sum()),
        "never_hidden_breakdown": {
            "zero_frequency_(l1=0)": int(((~covered) & (l1 == 0)).sum()),
            "outer_(l1>8)": int(((~covered) & (l1 > 8)).sum()),
            "other": int(((~covered) & (l1 > 0) & (l1 <= 8)).sum()),
        },
        "axis_frequencies_covered": {
            "row_axis_(j=0)": int(covered[:, C].sum()), "col_axis_(i=0)": int(covered[C, :].sum()), "of": S,
        },
        "share_of_grid_hidden_per_image_when_dfm_on": {k: round(v / (S * S), 4) for k, v in per_ring.items()},
        "probability_a_given_ring_is_a_candidate_per_step": p_on * k_draw / 8,
        "rings_drawn_per_step_when_on": k_draw,
        "rings_hidden_per_image_when_on": 1,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dfm_coverage.json"), "w") as f:
        json.dump(R, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d9d9d9"] + list(plt.get_cmap("viridis")(np.linspace(0, 1, 8))))
    fig, ax = plt.subplots(figsize=(5.6, 5))
    im = ax.imshow(ring_of, cmap=cmap, vmin=-0.5, vmax=8.5, extent=(-C - 0.5, C - 0.5, C - 0.5, -C - 0.5))
    for i in range(S):
        for j in range(S):
            ax.text(j - C, i - C, str(ring_of[i, j]) if ring_of[i, j] else "", ha="center", va="center",
                    fontsize=6, color="white" if ring_of[i, j] < 6 else "black")
    ax.plot(0, 0, "kx", ms=6)
    ax.set_xlabel("frequency index (columns)")
    ax.set_ylabel("frequency index (rows)")
    ax.set_title(f"DFM rings in the original code: {int(covered.sum())}/256 cells can be hidden,\n"
                 f"{R['never_hidden_breakdown']['outer_(l1>8)']} outer cells (grey) and the zero frequency (x) never",
                 fontsize=9)
    cb = fig.colorbar(im, ax=ax, ticks=range(0, 9), fraction=0.046)
    cb.ax.set_yticklabels(["never"] + [f"ring {k}" for k in range(1, 9)], fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "dfm_coverage.png"), dpi=200)
    print(json.dumps({k: R[k] for k in ("cells_per_ring", "cells_covered_by_some_ring", "cells_never_hidden",
                                         "never_hidden_breakdown", "axis_frequencies_covered",
                                         "probability_a_given_ring_is_a_candidate_per_step")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "q2"))
    main(ap.parse_args().out_dir)
