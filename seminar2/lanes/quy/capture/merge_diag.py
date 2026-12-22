"""Join the per-seed diagnosis files of one group and apply verdict.py.  python merge_diag.py OUT base 2022 2023 2024"""
import json
import subprocess
import sys
from pathlib import Path


def merge(out, group, seeds):
    """Models from every seed; the planted controls are the same run in each part, so the first one is kept."""
    parts = [json.load(open(f"{out}/diag/{group}_s{s}/diag.json")) for s in seeds]
    m = parts[0]
    for p in parts[1:]:
        m["models"].update(p["models"])
    f = f"{out}/diag/{group}.json"
    json.dump(m, open(f, "w"), indent=1)
    v = subprocess.run([sys.executable, str(Path(__file__).with_name("verdict.py")), f], capture_output=True, text=True, check=True)
    open(f"{out}/diag/{group}_verdict.json", "w").write(v.stdout)
    return json.loads(v.stdout)


def summary(v):
    f = v["models"]["fsl_official"]
    return f"GATE {v['gate_to_improvement']} A2 {v['anchors']['A2_pass']} D1 {f['D1_blind_spot']} D2 {f['D2_cause']} mode {f['dfi_mode']}"


if __name__ == "__main__":
    r = merge(sys.argv[1], sys.argv[2], sys.argv[3:])
    print(summary(r) if "gate_to_improvement" in r else json.dumps(r["anchors"])[:600])
