"""Create the private dataset <account>/bm-minh-boxes (the MTCNN box file in data/) on each given Kaggle account.

  python3 seminar2/lanes/minh/upload_boxes.py minh2duy daosyduyminh osduyminh
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

POOL = Path.home() / "PhD_Farming/infra/kaggle_for_research/scripts/kaggle_pool.py"
BOX = Path(__file__).resolve().parent / "data" / "synthaspoof_mtcnn_boxes.json.gz"
SLUG = "bm-minh-boxes"


def pool(*a):
    r = subprocess.run([sys.executable, str(POOL), *a], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"pool command failed for {a[0]}: {(r.stdout + r.stderr)[-500:]}")
    return (r.stdout + r.stderr).strip()


for acct in sys.argv[1:]:
    try:
        have = pool("run", acct, "--", "datasets", "files", f"{acct}/{SLUG}")
    except RuntimeError:
        have = ""
    if BOX.name in have or BOX.name.removesuffix(".gz") in have:
        print(f"{acct}: present")
        continue
    d = Path(tempfile.mkdtemp())
    shutil.copy2(BOX, d / BOX.name)
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": SLUG, "id": f"{acct}/{SLUG}", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}), encoding="utf-8")
    try:
        print(f"{acct}: {pool('run', acct, '--', 'datasets', 'create', '-p', str(d), '-q')[-200:]}")
        listed = pool("run", acct, "--", "datasets", "files", f"{acct}/{SLUG}")
        if BOX.name not in listed and BOX.name.removesuffix(".gz") not in listed:
            raise RuntimeError(f"{acct}: dataset created but box file not listed")
    finally:
        shutil.rmtree(d, ignore_errors=True)
