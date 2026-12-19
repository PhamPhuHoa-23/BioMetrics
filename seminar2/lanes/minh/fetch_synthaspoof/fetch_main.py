"""Fetch SynthASpoof from the public Google Drive link in the official README, drop macOS junk, record hash and counts."""
import hashlib, json, os, shutil, subprocess, sys, time, zipfile

FILE_ID = "12s7V6wcY1F-BNlKA1aIVVulz-vj8lcoB"
TMP = "/kaggle/tmp"
OUT = "/kaggle/working"
os.makedirs(TMP, exist_ok=True)
R = {"file_id": FILE_ID, "t0": time.time()}

def dump():
    R["elapsed_s"] = round(time.time() - R["t0"], 1)
    json.dump(R, open(f"{OUT}/fetch_status.json", "w"), indent=1)

try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    import gdown
    raw = f"{TMP}/raw.bin"
    gdown.download(id=FILE_ID, output=raw, quiet=False)
    R["raw_bytes"] = os.path.getsize(raw)
    R["is_zip"] = zipfile.is_zipfile(raw)
    dump()
    if not R["is_zip"]:
        with open(raw, "rb") as f:
            R["head"] = f.read(300).decode("latin1")
        raise SystemExit("downloaded file is not a zip")
    z = zipfile.ZipFile(raw)
    names = z.namelist()
    junk = [n for n in names if n.startswith("__MACOSX") or n.endswith(".DS_Store") or os.path.basename(n).startswith("._")]
    pngs = [n for n in names if n.lower().endswith(".png") and n not in set(junk)]
    R.update(members=len(names), junk=len(junk), pngs=len(pngs))
    top = {}
    for n in pngs:
        parts = n.split("/")
        k = "/".join(parts[:-1][-2:])
        top[k] = top.get(k, 0) + 1
    R["folders"] = dict(sorted(top.items())[:20])
    z.close()
    dump()
    if junk:
        subprocess.run(["zip", "-q", "-d", raw, "__MACOSX/*", "*.DS_Store", "*/._*"], check=False)
    dest = f"{OUT}/SynthASpoof.zip"
    shutil.move(raw, dest)
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    R["sha256"] = h.hexdigest()
    R["final_bytes"] = os.path.getsize(dest)
    z = zipfile.ZipFile(dest)
    R["final_pngs"] = sum(1 for n in z.namelist() if n.lower().endswith(".png"))
    R["final_members"] = len(z.namelist())
    R["status"] = "ok"
except BaseException as e:
    R["status"] = "error"
    R["error"] = repr(e)
finally:
    dump()
    print(json.dumps(R, indent=1))
