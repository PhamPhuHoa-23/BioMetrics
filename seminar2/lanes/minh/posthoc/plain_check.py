"""Plain-arm check (PREREG_NOTE.md amendment 1): new plain item scores versus the 2026-11-13 cross-data run."""
import glob, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
old = json.loads((HERE.parents[2] / "results/crossdata_allseeds_20261113/crossdata_results.json").read_text())
out = {}
for fam in ("fsl", "erm"):
    items = json.loads((HERE / f"out/{fam}/ph_meta.json").read_text())["items"]
    pos = {i["file"]: n for n, i in enumerate(items)}
    assert len(pos) == len(items) == len(old["items"]) == 137
    for f in sorted(glob.glob(str(HERE / f"out/{fam}/ph_{fam}_nuaa_*.json"))):
        d = json.loads(Path(f).read_text())
        new = np.array([d["plain"]["s"][pos[o["file"]]] for o in old["items"]])
        ref = np.array([o["scores"][d["name"]] for o in old["items"]])
        out[d["name"]] = {"max_abs_diff": float(np.abs(new - ref).max()), "mean_abs_diff": float(np.abs(new - ref).mean())}
(HERE / "plain_check.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, v)
