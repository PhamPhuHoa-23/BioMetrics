"""Recompute the reported NUAA / cross-data numbers from committed JSON files only (no data, no GPU).

Steps (all CPU, well under a minute):
  1. copies the committed result folders (`git archive HEAD`, so local edits never leak in)
     into a temporary directory and re-runs their own aggregation scripts there:
       seminar2/results/nuaa_seeds_20261113/aggregate.py      -> summary.json
       seminar2/results/nuaa_ablation_20261118/aggregate.py   -> summary.json
       seminar2/results/crossdata_allseeds_20261113/bootstrap.py -> bootstrap_ci.json
     and checks that each regenerated file is byte-identical to the committed one;
  2. runs seminar2/eval/metrics.py on the committed per-image cross-data scores
     (crossdata_results.json: NUAA-trained FSL / ResNet-18 checkpoints scored on the public
     Unidata + Axon samples) at threshold 0.5, writing the 5-metric JSON and ROC / DET PNGs.

  python seminar2/repro/recompute_from_release.py               # writes tmp/recompute/
  python seminar2/repro/recompute_from_release.py --out tmp/x --skip-git-check
"""
from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FOLDERS = ["nuaa_v2_20261112", "nuaa_seeds_20261113", "nuaa_ablation_20261118", "crossdata_allseeds_20261113"]
SCRIPTS = [
    ("nuaa_seeds_20261113/aggregate.py", "nuaa_seeds_20261113/summary.json"),
    ("nuaa_ablation_20261118/aggregate.py", "nuaa_ablation_20261118/summary.json"),
    ("crossdata_allseeds_20261113/bootstrap.py", "crossdata_allseeds_20261113/bootstrap_ci.json"),
]


def _export_committed(dst: Path) -> None:
    for d in FOLDERS:
        blob = subprocess.run(
            ["git", "archive", "HEAD", f"seminar2/results/{d}"], cwd=REPO_ROOT, capture_output=True, check=True
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
            try:
                tf.extractall(dst, filter="data")
            except TypeError:  # Python without tarfile extraction filters
                tf.extractall(dst)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "tmp" / "recompute")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--skip-git-check", action="store_true", help="skip step 1 (e.g. no git in a zip copy)")
    a = ap.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("*\n", encoding="utf-8")
    ok_all = True

    if not a.skip_git_check:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _export_committed(tmp)
            for script, product in SCRIPTS:
                r = subprocess.run([sys.executable, str(tmp / "seminar2/results" / script)], cwd=tmp,
                                   capture_output=True, text=True)
                regen = (tmp / "seminar2/results" / product).read_bytes()
                committed = (REPO_ROOT / "seminar2/results" / product).read_bytes()
                same = r.returncode == 0 and regen == committed
                ok_all &= same
                print(f"[{'OK ' if same else 'DIFF'}] {script} -> {product} "
                      f"(rc={r.returncode}, {'byte-identical' if same else 'differs from committed file'})")
                (out / product.replace("/", "__")).write_bytes(regen)
                if r.returncode != 0:
                    print(r.stderr[-2000:])

    from seminar2.eval.metrics import main as metrics_main

    cd = REPO_ROOT / "seminar2/results/crossdata_allseeds_20261113/crossdata_results.json"
    print()
    metrics_main([
        "--crossdata", str(cd), "--threshold", str(a.threshold),
        "--json-out", str(out / "crossdata_5metrics.json"), "--plot-dir", str(out / "plots"),
    ])
    print(f"\nall regenerated summaries identical to committed: {ok_all}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
