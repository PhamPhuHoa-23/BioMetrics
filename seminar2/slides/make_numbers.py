"""Write numbers.tex (LaTeX macros) from the result JSON files, so no number on a slide is typed by hand.

  python3 seminar2/slides/make_numbers.py
"""
import json
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"
out = []


def m(name, value, fmt="{:.2f}"):
    s = fmt.format(value).replace(".", "{,}")
    out.append(f"\\newcommand{{\\{name}}}{{{s}}}")
    out.append(f"\\newcommand{{\\{name}Raw}}{{{value:.4f}}}")  # plain number for pgfplots


nuaa = json.loads((R / "nuaa_20261111/nuaa_results.json").read_text())


def dedup(ev):
    d = {e["step"]: e for e in ev}
    return [d[k] for k in sorted(d)]


for model, key in (("fsl", "Fsl"), ("erm", "Erm")):  # run 1 (seed and baseline optimizer not yet fixed)
    runs = [dedup(x["evals"]) for x in nuaa[model]]
    best = [max(ev, key=lambda e: e["auc"] - e["hter"]) for ev in runs]
    m(f"nuaaVone{key}BestHter", st.mean(e["hter"] * 100 for e in best))

v2 = json.loads((R / "nuaa_v2_20261112/summary.json").read_text())["models"]
for model, key in (("fsl", "Fsl"), ("erm", "Erm")):  # first 3 seeds only, for the "3 seeds looked stable" contrast
    x = v2[model]
    m(f"nuaaThree{key}FinalHterSd", x["final_hter"][1])

seeds = json.loads((R / "nuaa_seeds_20261113/summary.json").read_text())
for arm, key in (("fsl", "Fsl"), ("erm", "Erm"), ("fslk4", "Fslk")):
    x = seeds["arms"][arm]
    m(f"nuaa{key}N", x["n"], "{:d}")
    for k, n in (("best_hter", "BestHter"), ("best_auc", "BestAuc"), ("final_hter", "FinalHter"), ("final_auc", "FinalAuc")):
        m(f"nuaa{key}{n}", x[k][0])
        m(f"nuaa{key}{n}Sd", x[k][1])
    m(f"nuaa{key}FinalMedian", x["final_hter_median"])
    m(f"nuaa{key}FinalMin", x["final_hter_range"][0], "{:.1f}")
    m(f"nuaa{key}FinalMax", x["final_hter_range"][1], "{:.1f}")
    m(f"nuaa{key}Collapsed", x["final_hter_over_20pct"], "{:d}")
    for i, s_ in enumerate(sorted(x["per_seed"])):
        m(f"nuaa{key}Final{'ABCDEFGH'[i]}", x["per_seed"][s_]["final_hter"], "{:.1f}")
abl = json.loads((R / "nuaa_ablation_20261118/summary.json").read_text())
for arm, key in (("fslk4", "AblKfour"), ("fslnolf", "AblNolf")):
    x = abl["arms"][arm]
    m(f"{key}N", x["n"], "{:d}")
    m(f"{key}FinalHter", x["final_hter"][0])
    m(f"{key}FinalHterSd", x["final_hter"][1])
    m(f"{key}BestHter", x["best_hter"][0])
    m(f"{key}Collapsed", x["final_over_20pct"], "{:d}")
    for k, n in (("final_hter", "Final"), ("best_hter", "Best")):
        d = abl[f"A_{arm}_minus_fsl"][k]
        m(f"{key}Diff{n}", d["mean_diff"])
        m(f"{key}Diff{n}Lo", d["ci95"][0])
        m(f"{key}Diff{n}Hi", d["ci95"][1])
c = seeds["fsl_vs_erm_final"]
m("nuaaFslBetterSeeds", c["fsl_better_seeds"], "{:d}")
m("nuaaSdRatio", c["sd_ratio_fsl_over_erm"])
m("nuaaSdRatioLo", c["sd_ratio_ci95"][0])
m("nuaaSdRatioHi", c["sd_ratio_ci95"][1])

demo = json.loads((R / "democheck_20261112/demo_check.json").read_text())
m("demoAuc", demo["test_at_train_thr"]["auc"] * 100)
m("demoHter", demo["test_at_train_thr"]["hter"] * 100)
m("demoApcer", demo["test_at_train_thr"]["apcer"] * 100)
m("demoBpcer", demo["test_at_train_thr"]["bpcer"] * 100)
m("demoThr", demo["threshold_from_train_eer"], "{:.3f}")

cd = json.loads((R / "crossdata_20261112/crossdata_results.json").read_text())["summary"]
names = {"print_a4": "PrintA", "print_cutout": "PrintCut", "replay_screen": "Replay",
         "mask_3d_mannequin": "Mannequin", "all_attacks": "All"}
for k, n in names.items():
    m(f"cd{n}Auc", cd[k]["auc_vs_live"], "{:.3f}")
    m(f"cd{n}Apcer", cd[k]["apcer@0.057"] * 100, "{:.0f}")
    out.append(f"\\newcommand{{\\cd{n}N}}{{{cd[k]['n']}}}")
m("cdLiveBpcer", cd["live"]["bpcer@0.057"] * 100, "{:.1f}")
out.append(f"\\newcommand{{\\cdLiveN}}{{{cd['live']['n']}}}")

ci = json.loads((R / "crossdata_20261112/bootstrap_ci.json").read_text())["groups"]
for k, n in names.items():
    lo, hi = ci[k]["ci95"]
    out.append(f"\\newcommand{{\\cd{n}Ci}}{{{lo:.2f}; {hi:.2f}}}".replace(".", "{,}"))

ca = json.loads((R / "crossdata_allseeds_20261113/bootstrap_ci.json").read_text())  # 6 seeds per model
m("cdvSeeds", len(ca["seeds"]["fsl_best"]), "{:d}")
for arm, key in (("fsl_best", "Fsl"), ("erm_best", "Erm"), ("fsl_final", "FslFin"), ("erm_final", "ErmFin")):
    for k, n in names.items():
        m(f"cdv{key}{n}Auc", ca["arms"][arm][k]["mean"], "{:.3f}")
    a = ca["arms"][arm]["all_attacks"]
    m(f"cdv{key}AllMin", a["min"], "{:.2f}")
    m(f"cdv{key}AllMax", a["max"], "{:.2f}")
    ss = ca["seeds"][arm]
    p_ = arm.split("_")[0] + "_nuaa_" + arm.split("_")[1]
    m(f"cdv{key}ApcerHalf", st.mean(ca["at_0.5"][f"{p_}_s{s}"]["apcer"] for s in ss), "{:.0f}")
    m(f"cdv{key}BpcerHalf", st.mean(ca["at_0.5"][f"{p_}_s{s}"]["bpcer"] for s in ss), "{:.0f}")
for w, key in (("best", "All"), ("final", "Final")):
    d = ca["paired"][f"fsl_minus_erm_{w}"]["all_attacks"]
    m(f"cdvDiff{key}", d["mean"], "{:.3f}")
    out.append(f"\\newcommand{{\\cdvDiff{key}Ci}}{{{d['ci95'][0]:.3f}; {d['ci95'][1]:.3f}}}".replace(".", "{,}"))
    m(f"cdvFslBetter{key}", d["fsl_better_seeds"], "{:d}")
m("cdvFslSeedTwoAllAuc", ca["per_model"]["fsl_nuaa_best_s2022"]["all_attacks"], "{:.3f}")
# headline cross-data numbers: FSL, 6 seeds, code-rule checkpoint; APCER/BPCER at the fixed threshold 0.5
ci = json.loads((R / "crossdata_allseeds_20261113/crossdata_results.json").read_text())["items"]
fs = [f"fsl_nuaa_best_s{s}" for s in ca["seeds"]["fsl_best"]]
for k, n in list(names.items()):
    a = ca["arms"]["fsl_best"][k]
    m(f"cds{n}Auc", a["mean"], "{:.3f}")
    out.append(f"\\newcommand{{\\cds{n}Ci}}{{{a['ci95'][0]:.2f}; {a['ci95'][1]:.2f}}}".replace(".", "{,}"))
    types = [k] if k != "all_attacks" else ["print_a4", "print_cutout", "replay_screen", "mask_3d_mannequin"]
    sp = [r for r in ci if r["type"] in types]
    m(f"cds{n}Apcer", 100 * st.mean(st.mean(r["scores"][f] < 0.5 for r in sp) for f in fs), "{:.0f}")
    m(f"cds{n}N", len(sp), "{:d}")
lv = [r for r in ci if r["type"] == "live"]
m("cdsLiveBpcer", 100 * st.mean(st.mean(r["scores"][f] >= 0.5 for r in lv) for f in fs), "{:.0f}")
m("cdvFslkAllAuc", ca["arms"]["fslk4_best"]["all_attacks"]["mean"], "{:.3f}")

items = json.loads((R / "crossdata_20261112/crossdata_results.json").read_text())["items"]
pos = {"live": 5, "print_a4": 4, "print_cutout": 3, "replay_screen": 2, "mask_3d_mannequin": 1}
dat = Path(__file__).parent / "data"
dat.mkdir(exist_ok=True)
for t, y in pos.items():
    sc = sorted(r["score"] for r in items if r["type"] == t)
    rows = [f"{max(s, 1e-6):.6g} {y + 0.28 * (((i * 0.618034) % 1) - 0.5):.3f}" for i, s in enumerate(sc)]
    (dat / f"cd_{t}.dat").write_text("s y\n" + "\n".join(rows) + "\n")

web = json.loads((R / "webui_check_20261112/webui_check.json").read_text())
out.append(f"\\newcommand{{\\webAcc}}{{{round(web['accuracy_at_0.057'] * len(web['cropped_cases']))}/{len(web['cropped_cases'])}}}")
ms = sorted(r["ms"] for r in web["cropped_cases"][1:])  # drop the first call (model warm-up)
out.append(f"\\newcommand{{\\webMs}}{{{round(ms[0])} đến {round(ms[-1])}}}")

(Path(__file__).parent / "numbers.tex").write_text("% generated by make_numbers.py; do not edit\n" + "\n".join(out) + "\n")
print("\n".join(out))
