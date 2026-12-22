"""Q1: do NUAA's official train and test lists share people, sessions or images?

Reads only the four split lists of the NUAA Detectedface archive
(client_train_face.txt, client_test_face.txt, imposter_train_face.txt, imposter_test_face.txt).
No image is opened or saved; the output holds ids and counts only.

NUAA file names follow ID_glasses_pos_session_picNo (readme of the archive), for example
0001_00_00_01_0.jpg: person 0001, no glasses, position 00, session 01, picture 0.
The person id is read twice, from the folder and from the file name, and the two must agree.
Overlap is reported at four levels, from coarse to fine:
  person              same person id in train and test
  person + session    same person recorded in the same session in train and test
  file name           the same image (same class folder, same name) listed in both splits
  cross class         a person who is a client (live) in one split and an imposter (photo) in the other

Local:  python check_nuaa_overlap.py --src <dir with the extracted Detectedface folder> --out nuaa_overlap.json
Kaggle: build_q1_kernel.py prepends NUAA_ID = '<drive id>' and the script downloads the archive itself.
"""
import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys

NAME = re.compile(r"^(?P<id>\d{4})_(?P<glasses>\d{2})_(?P<pos>\d{2})_(?P<session>\d{2})_(?P<pic>\d+)")
LISTS = {(c, s): f"{c}_{s}_face.txt" for c in ("client", "imposter") for s in ("train", "test")}


def find_lists(src):
    found = {}
    for key, fname in LISTS.items():
        hits = glob.glob(os.path.join(src, "**", fname), recursive=True)
        if len(hits) != 1:
            sys.exit(f"expected one {fname} under {src}, found {len(hits)}")
        found[key] = hits[0]
    return found


def parse_list(path):
    """Return one dict per entry; bad lines are kept with ok=False so they are counted, not dropped."""
    rows = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            if not line.strip():
                continue
            rel = line.split()[0].replace("\\", "/")
            folder, fname = (rel.split("/", 1) + [""])[:2] if "/" in rel else ("", rel)
            m = NAME.match(os.path.basename(fname))
            row = {"rel": rel, "folder": folder, "file": os.path.basename(fname), "ok": bool(m)}
            if m:
                row.update(m.groupdict())
            rows.append(row)
    return rows


def audit(src):
    paths = find_lists(src)
    R = {"lists": {f"{c}_{s}": os.path.relpath(p, src) for (c, s), p in paths.items()}, "per_list": {}}
    data = {key: parse_list(p) for key, p in paths.items()}

    for (c, s), rows in data.items():
        good = [r for r in rows if r["ok"]]
        missing = sum(not os.path.exists(os.path.join(os.path.dirname(paths[(c, s)]),
                                                      "ClientFace" if c == "client" else "ImposterFace", r["rel"]))
                      for r in rows)
        R["per_list"][f"{c}_{s}"] = {
            "n_entries": len(rows),
            "n_unparsed": len(rows) - len(good),
            "folder_vs_name_id_mismatch": sum(r["folder"] != r["id"] for r in good if r["folder"]),
            "n_files_missing_on_disk": missing,
            "n_persons": len({r["id"] for r in good}),
            "sessions": sorted({r["session"] for r in good}),
            "images_per_person": dict(sorted(collections.Counter(r["id"] for r in good).items())),
            "sessions_per_person": {p: sorted({r["session"] for r in good if r["id"] == p})
                                    for p in sorted({r["id"] for r in good})},
        }

    def ids(split, cls=None, level="person"):
        out = set()
        for (c, s), rows in data.items():
            if s != split or (cls and c != cls):
                continue
            for r in rows:
                if not r["ok"]:
                    continue
                out.add({"person": r["id"], "session": (r["id"], r["session"]), "file": (c, r["file"])}[level])
        return out

    def overlap(level, cls=None):
        tr, te = ids("train", cls, level), ids("test", cls, level)
        both = tr & te
        fmt = (lambda x: "/".join(x)) if level in ("session", "file") else (lambda x: x)
        return {"n_train": len(tr), "n_test": len(te), "n_both": len(both),
                "both": sorted(fmt(x) for x in both)}

    R["overlap"] = {
        "person": overlap("person"),
        "person_client_only": overlap("person", "client"),
        "person_imposter_only": overlap("person", "imposter"),
        "person_session": overlap("session"),
        "person_session_client_only": overlap("session", "client"),
        "person_session_imposter_only": overlap("session", "imposter"),
        "file_name": overlap("file"),
    }
    cl = {s: ids(s, "client") for s in ("train", "test")}
    im = {s: ids(s, "imposter") for s in ("train", "test")}
    R["overlap"]["cross_class"] = {
        "client_train_and_imposter_test": sorted(cl["train"] & im["test"]),
        "imposter_train_and_client_test": sorted(im["train"] & cl["test"]),
    }
    tr, te = ids("train"), ids("test")
    R["summary"] = {
        "persons_train": sorted(tr), "persons_test": sorted(te),
        "persons_in_both": sorted(tr & te), "persons_test_only": sorted(te - tr), "persons_train_only": sorted(tr - te),
        "sessions_shared_by_train_and_test": R["overlap"]["person_session"]["n_both"],
        "images_shared_by_train_and_test": R["overlap"]["file_name"]["n_both"],
    }
    return R


def kaggle_fetch(drive_id, dest):
    os.makedirs(dest, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    import gdown
    z = os.path.join(dest, "nuaa_detectedface.zip")
    gdown.download(id=drive_id, output=z, quiet=True)
    subprocess.run(["unzip", "-q", "-o", z, "-d", dest], check=True)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="directory that contains the extracted Detectedface folder")
    ap.add_argument("--out", default="nuaa_overlap.json")
    a, _ = ap.parse_known_args()
    if "NUAA_ID" in globals():  # Kaggle kernel built by build_q1_kernel.py
        a.src = kaggle_fetch(NUAA_ID, "/kaggle/tmp/nuaa")  # noqa: F821
        a.out = "/kaggle/working/nuaa_overlap.json"
    if not a.src:
        ap.error("--src is required outside Kaggle")
    R = audit(a.src)
    with open(a.out, "w") as f:
        json.dump(R, f, indent=1)
    print(json.dumps({k: v for k, v in R["per_list"].items()}, indent=1, default=str)[:3000])
    print(json.dumps(R["summary"], indent=1))
    print(json.dumps(R["overlap"]["cross_class"], indent=1))
