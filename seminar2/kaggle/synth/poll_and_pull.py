"""Poll the end-of-term SynthASpoof kernels and pull their small outputs when they stop.

Reads the campaign list (TSV: label, owner, slug, wave, runs), checks every kernel's status
every --interval seconds, and when a kernel is terminal (COMPLETE, ERROR, CANCEL...) downloads
only json / json.gz / log / md files (never checkpoints or images) into
seminar2/results/synthaspoof_final_20261217/<slug>/, keeping the run sub-folders
(<model>_s<seed>/results.json, predictions.json.gz, train.log). Exits when every kernel is
terminal and pulled. State is written to poll_state.json in the results folder.

Run in the background from the repo root:
  python seminar2/kaggle/synth/poll_and_pull.py            # loop, 10 min
  python seminar2/kaggle/synth/poll_and_pull.py --once     # one pass
Credentials come from the kaggle-research skill helper; nothing is printed or stored here.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/.claude/skills/kaggle-research"))
from kaggle_acc import kaggle  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CAMPAIGN = Path(__file__).with_name("campaign_20261217.tsv")
RESULTS = ROOT / "seminar2/results/synthaspoof_final_20261217"
PATTERN = r".*\.(json|json\.gz|log|md)$"
TERMINAL = ("COMPLETE", "ERROR", "CANCEL", "CANCELLED")


def read_campaign(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        label, owner, slug, wave, runs = (line.split("\t") + [""] * 5)[:5]
        rows.append({"label": label, "owner": owner, "slug": slug, "wave": wave, "runs": runs})
    return rows


def status(row: dict) -> str:
    try:
        r = kaggle(row["label"], "kernels", "status", f"{row['owner']}/{row['slug']}", timeout=120)
    except Exception as e:  # noqa: BLE001
        return f"POLL_FAIL {type(e).__name__}"
    txt = (r.stdout + r.stderr).strip().splitlines()
    txt = [t for t in txt if "outdated" not in t]
    s = txt[-1] if txt else "?"
    for key in ("COMPLETE", "RUNNING", "QUEUED", "ERROR", "CANCEL"):
        if key in s.upper():
            return key
    return s[-80:]


def results_dir(row: dict) -> Path:
    """K2 ablation kernels go to ablation_official_20261217 (smoke under smoke/), the rest to RESULTS."""
    if row["wave"].startswith("K2"):
        base = ROOT / "seminar2/results/ablation_official_20261217"
        return base / "smoke" if "smoke" in row["wave"] else base
    return RESULTS


def pull(row: dict, tmp_root: Path) -> dict:
    tmp = tmp_root / row["slug"]
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    r = kaggle(row["label"], "kernels", "output", f"{row['owner']}/{row['slug']}", "-p", str(tmp),
               "--file-pattern", PATTERN, "-o", "-q", timeout=1800)
    dst = results_dir(row) / row["slug"]
    n = 0
    for f in tmp.rglob("*"):
        if f.is_file() and (f.name.endswith((".json", ".json.gz", ".log", ".md"))):
            rel = f.relative_to(tmp)
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / rel)
            n += 1
    info = {"files": n, "rc": r.returncode}
    st = dst / "status.json"
    if st.exists():
        try:
            s = json.loads(st.read_text(encoding="utf-8"))
            info["gpu"] = s.get("gpu", "")
            info["abort"] = s.get("abort")
            info["nuaa"] = s.get("nuaa")
            info["runs"] = [(x["model"], x["seed"], x["rc"], x.get("wall_min")) for x in s.get("results", [])]
        except Exception as e:  # noqa: BLE001
            info["status_err"] = str(e)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, default=CAMPAIGN)
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--tmp", type=Path, default=Path("D:/tmp/bm-fin-pull"))
    ap.add_argument("--max-hours", type=float, default=14.0)
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    state_p = RESULTS / "poll_state.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.exists() else {}
    t0 = time.time()
    while True:
        rows = read_campaign(a.campaign)
        for row in rows:
            k = f"{row['owner']}/{row['slug']}"
            cur = state.get(k, {})
            if cur.get("pulled"):
                continue
            s = status(row)
            cur.update(status=s, checked=time.strftime("%Y-%m-%d %H:%M:%S"), wave=row["wave"], runs=row["runs"])
            if s in TERMINAL:
                try:
                    cur["pull"] = pull(row, a.tmp)
                    cur["pulled"] = True
                except Exception as e:  # noqa: BLE001
                    cur["pull_error"] = f"{type(e).__name__}: {e}"[:200]
            state[k] = cur
            print(f"{time.strftime('%H:%M:%S')} {k:52} {s:10} {'pulled' if cur.get('pulled') else ''}", flush=True)
        state_p.write_text(json.dumps(state, indent=1), encoding="utf-8")
        done = all(state.get(f"{r['owner']}/{r['slug']}", {}).get("pulled") for r in rows)
        if done or a.once or (time.time() - t0) / 3600 > a.max_hours:
            print("all terminal and pulled" if done else "stopping (once / max-hours)", flush=True)
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    raise SystemExit(main())
