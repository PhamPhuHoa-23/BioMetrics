"""Read the numbers that the narration quotes from the recorded run itself (rec/ of bm-quy-video-record).

  python fill_values.py --rec ~/working_space/.work/biometrics/out_record/rec

Writes <rec>/values.json. A value that cannot be read from the run is left out, so make_audio.py refuses to read
the sentence that needs it instead of reading a guess.
"""
import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
REF_NUAA = os.path.join(REPO, "seminar2/results/nuaa_v2_20261112/biometrics-s2-nuaa-cpu-fsl-2022/nuaa_results.json")


def nuaa_best(path):
    txt = open(path).read()
    ev = {int(s): (float(h), float(a)) for s, h, a in
          re.findall(r"Eval Step (\d+), EER \S+, HTER (\S+), TPR5% \S+, AUC (\S+),", txt)}
    best = max(ev, key=lambda s: ev[s][1] - ev[s][0])  # the code's own rule: max AUC - HTER
    return best, ev[best][0], ev[best][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    a = ap.parse_args()
    tl = json.load(open(os.path.join(a.rec, "timeline.json")))
    ev = {e.get("label"): e for e in tl["events"] if e.get("label")}
    v, src = {}, {}

    def put(k, val, where):
        v[k], src[k] = val, where

    if "pytest" in ev:
        m = re.search(r"(\d+) passed", "\n".join(ev["pytest"]["screen"]))
        if m and ev["pytest"]["rc"] == "0":
            put("n_pass", int(m.group(1)), "pytest screen")
    if "nuaa_train" in ev and ev["nuaa_train"]["rc"] == "0":
        put("nuaa_min", round(ev["nuaa_train"]["minutes"]), "timeline nuaa_train")
    rec_txt = os.path.join(a.rec, "files/docs/UniDefense/runs/FSL/NUAA_s2022/records.txt")
    if os.path.exists(rec_txt):
        step, hter, auc = nuaa_best(rec_txt)
        put("nuaa_auc", f"{auc:.3f}", f"records.txt step {step}")
        put("nuaa_hter", f"{100 * hter:.2f}", f"records.txt step {step}")
        put("nuaa_step", step, "records.txt")
    ref = json.load(open(REF_NUAA))["fsl"][0]["best_by_code_rule"]
    put("ref_nuaa_auc", f"{ref['auc']:.3f}", "group CPU run, committed")
    if "e1_train" in ev and ev["e1_train"]["rc"] == "0":
        put("e1_min", round(ev["e1_train"]["minutes"]), "timeline e1_train")
    e1 = os.path.join(a.rec, "files/runs/e1_fsl_official_s2022/results.json")
    if os.path.exists(e1):
        r = json.load(open(e1))
        put("e1_test_auc", f"{r['checkpoints']['final']['test_report']['auc']:.3f}", "results.json test_report")
        for key, name in (("crossdata_unidata_axon", "e1_ua_auc"), ("crossdata_nuaa", "e1_nuaa_auc")):
            rep = ((r.get(key) or {}).get("reports") or {}).get("final", {}).get("at_dev_threshold", {})
            if "auc" in rep:
                put(name, f"{rep['auc']:.2f}", f"results.json {key}")
    for lab, name in (("genuine", "gen_cos"), ("impostor", "imp_cos")):
        if lab in ev:
            m = re.search(r"Cosine / ngưỡng\s+([0-9.]+)", ev[lab].get("result", ""))
            if m:
                put(name, f"{float(m.group(1)):.2f}", f"demo page, {lab}")
    err = [e for e in tl["events"] if str(e.get("label", "")).startswith("error")]
    if err:
        m = re.search(r"Cosine / ngưỡng\s+([0-9.]+)", err[0].get("result", ""))
        if m:
            put("err_cos", f"{float(m.group(1)):.3f}", "demo page, error")
    json.dump({**v, "_source": src}, open(os.path.join(a.rec, "values.json"), "w"), indent=1, ensure_ascii=False)
    for k in v:
        print(f"  {k:14} {v[k]!s:>10}   {src[k]}")


if __name__ == "__main__":
    main()
