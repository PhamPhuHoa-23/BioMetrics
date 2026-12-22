"""Print the result of the runs just made in the video next to the same-seed runs the group committed.

  python seminar2/lanes/quy/video/show_results.py \
      --nuaa docs/UniDefense/runs/FSL/NUAA_s2022/records.txt \
      --e1 runs/e1_fsl_official_s2022/results.json

References (committed, same seed 2022, same code):
  NUAA  seminar2/results/nuaa_v2_20261112/biometrics-s2-nuaa-cpu-fsl-2022/nuaa_results.json (run on CPU)
  E1    seminar2/lanes/minh/e1/s2022/fsl_official_s2022/results.json (run on a T4)
A rerun on another device is not bit-identical, so the two columns are compared, not required to match.
"""
import argparse
import json
import re

REF_NUAA = "seminar2/results/nuaa_v2_20261112/biometrics-s2-nuaa-cpu-fsl-2022/nuaa_results.json"
REF_E1 = "seminar2/lanes/minh/e1/s2022/fsl_official_s2022/results.json"
REF_E1_SUMMARY = "seminar2/lanes/minh/e1/summary.json"  # per-seed cross-domain AUC, seeds 2022, 2023, 2024 in order


def nuaa_evals(path):
    txt = open(path).read()
    ev = {int(s): (float(h), float(a)) for s, h, a in
          re.findall(r"Eval Step (\d+), EER \S+, HTER (\S+), TPR5% \S+, AUC (\S+),", txt)}
    steps = sorted(ev)
    best = max(steps, key=lambda s: ev[s][1] - ev[s][0])  # the code's own rule: max AUC - HTER
    return {"best_by_code_rule": {"step": best, "hter": ev[best][0], "auc": ev[best][1]},
            "final": {"step": steps[-1], "hter": ev[steps[-1]][0], "auc": ev[steps[-1]][1]}}


def pct(x):
    return f"{100 * x:6.2f}"


def row(name, new, ref):
    print(f"  {name:42} {new:>14} {ref:>16}")


ap = argparse.ArgumentParser()
ap.add_argument("--nuaa")
ap.add_argument("--e1")
a = ap.parse_args()

if a.nuaa:
    new = nuaa_evals(a.nuaa)
    ref = json.load(open(REF_NUAA))["fsl"][0]
    print("\nNUAA, FSL (original code), seed 2022, 3000 steps            [%]")
    row("", "this video", "group (CPU)")
    for k, label in (("best_by_code_rule", "HTER, code's checkpoint rule"), ("final", "HTER, final step")):
        row(label + f" (step {new[k]['step']})", pct(new[k]["hter"]), pct(ref[k]["hter"]))
        row("AUC" + " " * 3 + f"(step {new[k]['step']})", pct(new[k]["auc"]), pct(ref[k]["auc"]))

if a.e1:
    new, ref = json.load(open(a.e1)), json.load(open(REF_E1))
    print("\nSynthASpoof E1, fsl_official, seed 2022, final checkpoint, dev-EER threshold   [%]")
    row("", "this video", "group (T4)")
    for k, label in (("auc", "test AUC"), ("hter", "test HTER")):
        row(label, pct(new["checkpoints"]["final"]["test_report"][k]), pct(ref["checkpoints"]["final"]["test_report"][k]))
    summ = json.load(open(REF_E1_SUMMARY))["per_config"]["fsl_official"]
    for key, label in (("crossdata_unidata_axon", "cross-domain AUC, Unidata+Axon"), ("crossdata_nuaa", "cross-domain AUC, NUAA")):
        rep = ((new.get(key) or {}).get("reports") or {}).get("final", {}).get("at_dev_threshold", {})
        row(label, pct(rep["auc"]) if "auc" in rep else "n/a", pct(summ[key]["auc_per_seed"][0]))
    print(f"  {'training time':42} {new['train_seconds'] / 60:11.1f} min {ref['train_seconds'] / 60:13.1f} min")
