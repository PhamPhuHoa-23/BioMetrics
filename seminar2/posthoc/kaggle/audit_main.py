"""NUAA subject-overlap audit (Kaggle CPU kernel body).

Downloads the official NUAA Detectedface archive (Drive id injected by build.py as NUAA_ID, never stored in the
repository), reads only the split list files (*.txt), and reports how many subject ids are in the train lists, in
the test lists and in both. Prints counts and id lists only; no image is opened or saved.
Subject id = first path component of each list entry (the per-subject folder); the file-name prefix is checked
against it.
"""
import collections, glob, json, os, subprocess, sys

W = "/kaggle/working"
T = "/kaggle/tmp/nuaa"
os.makedirs(T, exist_ok=True)
R = {}
R["pip"] = subprocess.run("pip install -q gdown 2>&1 | tail -1", shell=True, capture_output=True, text=True).returncode
p = subprocess.run(f"cd {T} && python -c \"import gdown; gdown.download(id='{NUAA_ID}', output='nuaa.zip', quiet=True)\" "  # noqa: F821
                   f"&& unzip -q -o nuaa.zip", shell=True, capture_output=True, text=True)
R["download_rc"] = p.returncode
lists = sorted(glob.glob(f"{T}/**/*.txt", recursive=True))
R["list_files"] = [os.path.relpath(f, T) for f in lists]
if not lists:
    json.dump(R, open(f"{W}/nuaa_split_audit.json", "w"), indent=1); print(R); sys.exit(1)


def entries(path):
    with open(path, encoding="latin-1") as f:
        return [l.split()[0].replace("\\", "/") for l in f if l.strip()]


per_list, ids = {}, collections.defaultdict(set)
for f in lists:
    name = os.path.basename(f)[:-4]
    ent = entries(f)
    subj = [e.split("/")[0] for e in ent]
    prefix = [os.path.basename(e).split("_")[0] for e in ent]
    per_list[name] = {"n_entries": len(ent), "n_subjects": len(set(subj)),
                      "subjects": sorted(set(subj)),
                      "images_per_subject": dict(sorted(collections.Counter(subj).items())),
                      "prefix_mismatch": sum(a != b for a, b in zip(subj, prefix))}
    split = "train" if "train" in name else ("test" if "test" in name else "other")
    ids[split] |= set(subj)
    ids[f"{split}_{'client' if 'client' in name else 'imposter'}"] |= set(subj)
R["per_list"] = per_list
tr, te = ids["train"], ids["test"]
R["summary"] = {"n_train_subjects": len(tr), "n_test_subjects": len(te), "n_both": len(tr & te),
                "n_union": len(tr | te), "train_subjects": sorted(tr), "test_subjects": sorted(te),
                "both": sorted(tr & te), "train_only": sorted(tr - te), "test_only": sorted(te - tr),
                "client_both": sorted(ids["train_client"] & ids["test_client"]),
                "imposter_both": sorted(ids["train_imposter"] & ids["test_imposter"])}
json.dump(R, open(f"{W}/nuaa_split_audit.json", "w"), indent=1)
print(json.dumps(R["summary"], indent=1))
for k, v in per_list.items():
    print(k, v["n_entries"], v["n_subjects"], v["subjects"], "prefix_mismatch", v["prefix_mismatch"])
