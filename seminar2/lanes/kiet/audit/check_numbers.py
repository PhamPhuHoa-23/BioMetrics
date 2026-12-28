"""Recompute the numbers of final/report/numbers.tex (and a few figures typed directly into the chapters)
from the committed result files, and compare them with what the report prints.

Usage (repo root):  python seminar2/lanes/kiet/audit/check_numbers.py [--md out.md]
Exit code 0 when every check matches, 1 otherwise. Needs only the standard library.

Every check reads a committed JSON file. Numbers whose source is a Markdown table, the paper PDF or a file that
is not in git (predictions.json.gz) are listed in number_audit_final.md, not here.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REPORT = ROOT / "final" / "report"
MINH = ROOT / "seminar2" / "lanes" / "minh"


def load(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def num(x: float, nd: int = 2, sign: bool = False) -> str:
    s = f"{abs(x):.{nd}f}".replace(".", ",")
    if round(x, nd) < 0:
        return "$-$" + s
    return ("+" + s) if sign else s


def pm(mean: float, sd: float, nd: int = 2, scale: float = 100.0) -> str:
    return f"{num(mean * scale, nd)} $\\pm$ {num(sd * scale, nd)}"


def diff_ci(p: dict, nd: int = 2, scale: float = 100.0) -> str:
    lo, hi = p["ci95_diff"]
    return f"{num(p['mean_diff'] * scale, nd, sign=True)} ({num(lo * scale, nd)}; {num(hi * scale, nd)})"


def macros() -> dict[str, str]:
    text = (REPORT / "numbers.tex").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}", text):
        out[m.group(1)] = m.group(2)  # greedy match ends at the last brace of the line
    return out


def cfg(summary: dict, name: str, split: str) -> dict:
    return summary["per_config"][name][split]


def checks() -> list[tuple[str, str, str]]:
    """(macro or 'file:pattern', expected text, source) triples."""
    c: list[tuple[str, str, str]] = []
    add = lambda k, v, s: c.append((k, v, s))

    # E1: ResNet-18 (erm) and FSL official, SynthASpoof, 3 seeds, final checkpoint
    e1 = load("seminar2/lanes/minh/e1/summary.json")
    src = "minh/e1/summary.json"
    for tag, name in (("Erm", "erm"), ("Fsl", "fsl_official")):
        t = cfg(e1, name, "test")
        add(f"syn{tag}TestAuc", pm(t["auc_mean"], t["auc_sd"]), src)
        add(f"syn{tag}TestHter", pm(t["hter_mean"], t["hter_sd"]), src)
        add(f"syn{tag}WorstApcer", pm(t["worst_apcer_mean"], t["worst_apcer_sd"]), src)
        u = cfg(e1, name, "crossdata_unidata_axon")
        add(f"syn{tag}CdAuc", pm(u["auc_mean"], u["auc_sd"]), src)
        n = cfg(e1, name, "crossdata_nuaa")
        add(f"syn{tag}NuaaAuc", pm(n["auc_mean"], n["auc_sd"]), src)

    # E2: fsl_base (three components off) against fsl_official in the same kernel
    e2, e2h = load("seminar2/lanes/minh/e2/summary.json"), load("seminar2/lanes/minh/e2/hter.json")
    src = "minh/e2/summary.json, hter.json"
    add("synAblTestAuc", pm(cfg(e2, "fsl_base", "test")["auc_mean"], cfg(e2, "fsl_base", "test")["auc_sd"]), src)
    add("synAblTestHter", pm(e2h["fsl_base"]["test"]["hter_mean"], e2h["fsl_base"]["test"]["hter_sd"]), src)
    add("synAblWorstApcer", pm(e2h["fsl_base"]["test"]["worst_apcer_mean"], e2h["fsl_base"]["test"]["worst_apcer_sd"]), src)
    for tag, split in (("Cd", "crossdata_unidata_axon"), ("Nuaa", "crossdata_nuaa")):
        b, o = cfg(e2, "fsl_base", split), cfg(e2, "fsl_official", split)
        add(f"synAbl{tag}Auc", pm(b["auc_mean"], b["auc_sd"]), src)
        add(f"synAblCtrl{tag}Auc", pm(o["auc_mean"], o["auc_sd"]), src)
        add(f"synAbl{tag}Diff", diff_ci(e2["paired"][f"fsl_official_minus_fsl_base|{split}|all"]), src)

    # E3: fsl_lite against fsl_official in the same kernel
    e3, e3h = load("seminar2/lanes/minh/e3/summary.json"), load("seminar2/lanes/minh/e3/hter.json")
    src = "minh/e3/summary.json, hter.json"
    t = cfg(e3, "fsl_lite", "test")
    add("synImpTestAuc", pm(t["auc_mean"], t["auc_sd"]), src)
    add("synImpTestHter", pm(e3h["fsl_lite"]["test"]["hter_mean"], e3h["fsl_lite"]["test"]["hter_sd"]), src)
    add("synImpWorstApcer", pm(e3h["fsl_lite"]["test"]["worst_apcer_mean"], e3h["fsl_lite"]["test"]["worst_apcer_sd"]), src)
    add("synImpCtrlTestHter", pm(e3h["fsl_official"]["test"]["hter_mean"], e3h["fsl_official"]["test"]["hter_sd"]), src)
    u, n = cfg(e3, "fsl_lite", "crossdata_unidata_axon"), cfg(e3, "fsl_lite", "crossdata_nuaa")
    add("synImpCdAuc", pm(u["auc_mean"], u["auc_sd"]), src)
    add("synImpNuaaAuc", pm(n["auc_mean"], n["auc_sd"]), src)
    add("synImpDiff", diff_ci(e3["paired"]["fsl_lite_minus_fsl_official|crossdata_unidata_axon|all"]), src)
    add("synImpNuaaDiff", diff_ci(e3["paired"]["fsl_lite_minus_fsl_official|crossdata_nuaa|all"]), src)

    # K3: one component off at a time on the official code
    k3, k3h = load("seminar2/lanes/minh/k3/summary.json"), load("seminar2/lanes/minh/k3/hter.json")
    src = "minh/k3/summary.json, hter.json"
    u, n = cfg(k3, "fsl_official", "crossdata_unidata_axon"), cfg(k3, "fsl_official", "crossdata_nuaa")
    add("kthreeCtrlUa", pm(u["auc_mean"], u["auc_sd"]), src)
    add("kthreeCtrlNuaa", pm(n["auc_mean"], n["auc_sd"]), src)
    for tag, name in (("Dfm", "nodfm"), ("Sim", "nosim"), ("Tri", "notri"), ("Lf", "nolf")):
        key = f"fsl_official_{name}_minus_fsl_official"
        add(f"kthree{tag}Ua", diff_ci(k3["paired"][f"{key}|crossdata_unidata_axon|all"]), src)
        add(f"kthree{tag}Nuaa", diff_ci(k3["paired"][f"{key}|crossdata_nuaa|all"]), src)
    hters = [v["test"]["hter_mean"] * 100 for v in k3h.values()]
    add("kthreeTestHter", f"{num(min(hters))} đến {num(max(hters))}", src)
    add("ch4-code.tex:số phép so", f"cả {len(k3['paired'])} phép so ghép cặp", src + " (paired comparisons)")

    # H3: SIM normalised per image
    h3, h3h = load("seminar2/lanes/minh/h3/summary.json"), load("seminar2/lanes/minh/h3/hter.json")
    src = "minh/h3/summary.json, hter.json"
    t = cfg(h3, "fsl_simps", "test")
    add("hthreeTestAuc", pm(t["auc_mean"], t["auc_sd"]), src)
    add("hthreeTestHter", pm(h3h["fsl_simps"]["test"]["hter_mean"], h3h["fsl_simps"]["test"]["hter_sd"]), src)
    add("hthreeCtrlTestHter", pm(h3h["fsl_official"]["test"]["hter_mean"], h3h["fsl_official"]["test"]["hter_sd"]), src)
    u, n = cfg(h3, "fsl_simps", "crossdata_unidata_axon"), cfg(h3, "fsl_simps", "crossdata_nuaa")
    add("hthreeUaAuc", pm(u["auc_mean"], u["auc_sd"]), src)
    add("hthreeNuaaAuc", pm(n["auc_mean"], n["auc_sd"]), src)
    add("hthreeUaDiff", diff_ci(h3["paired"]["fsl_simps_minus_fsl_official|crossdata_unidata_axon|all"]), src)
    add("hthreeNuaaDiff", diff_ci(h3["paired"]["fsl_simps_minus_fsl_official|crossdata_nuaa|all"]), src)

    # Same-code same-seed gap over four kernels
    gap = load("seminar2/lanes/minh/e2/replicate_gap.json")["max_same_seed_gap"]
    add("noiseUaMax", num(gap["crossdata_unidata_axon"] * 100, 1), "minh/e2/replicate_gap.json")
    add("noiseNuaaMax", num(gap["crossdata_nuaa"] * 100, 1), "minh/e2/replicate_gap.json")

    # Post-hoc: FSL, plain versus threshold from k = 5 live images (a1_k5)
    ph = load("seminar2/lanes/minh/posthoc/before_after.json")
    f = lambda k, m: num(ph[k][m]["mean"] * 100, 1).replace(",0", "") if ph[k][m]["mean"] == 1.0 else num(ph[k][m]["mean"] * 100, 1)
    add("posthocBefore", f"BPCER {f('fsl/plain', 'bpcer')}\\%, APCER xấu nhất {f('fsl/plain', 'worst_apcer')}\\%", "minh/posthoc/before_after.json")
    add("posthocAfter", f"BPCER {f('fsl/a1_k5', 'bpcer')}\\%, APCER xấu nhất {f('fsl/a1_k5', 'worst_apcer')}\\%", "minh/posthoc/before_after.json")
    rows = (("Trước hiệu chỉnh", "plain"), ("Ngưỡng từ 5 ảnh thật", "a1_k5"),
            ("Ngưỡng từ 10 ảnh thật", "a1_k10"), ("Kết hợp điểm một lớp", "fused"))
    for label, arm in rows:
        cells = [num(ph[f"{m}/{arm}"][k]["mean"] * 100, 1) for m in ("erm", "fsl")
                 for k in ("auc", "bpcer", "worst_apcer", "acer")]
        add(f"ch5-results.tex:{label}", f"{label} & " + " & ".join(cells) + " \\\\", "minh/posthoc/before_after.json (Table tab:posthoc)")

    # Latency on T4 and on the laptop CPU, cost of the improved model, 1:N search
    lat = load("seminar2/lanes/minh/latency/latency.json")["ms"]
    for tag, name in (("Fsl", "fsl_full"), ("Pruned", "fsl_pruned"), ("Improved", "fsl_lite"), ("Erm", "resnet18")):
        add(f"lat{tag}Gpu", num(lat[name]["median"], 1), "minh/latency/latency.json")
    cost = {m["model"]: m for m in load("analysis/results/model_cost_20261217.json")["models"]}
    for tag, name in (("Fsl", "fsl_core"), ("Pruned", "fsl_core_pruned"), ("Improved", "fsl_improved"), ("Erm", "erm")):
        add(f"lat{tag}Cpu", num(cost[name]["latency_ms_median"], 1), "analysis/results/model_cost_20261217.json")
    add("costImprovedParams", num(cost["fsl_improved"]["params_M"], 2), "analysis/results/model_cost_20261217.json")
    add("costImprovedGflops", num(cost["fsl_improved"]["gflops"], 2), "analysis/results/model_cost_20261217.json")
    add("costParams", num(cost["fsl_core"]["params_M"], 2), "analysis/results/model_cost_20261217.json")
    add("costGflops", num(cost["fsl_core"]["gflops"], 2), "analysis/results/model_cost_20261217.json")
    add("costPrunedGflops", num(cost["fsl_core_pruned"]["gflops"], 2), "analysis/results/model_cost_20261217.json")
    match = {r["n_templates"]: r for r in load("analysis/results/match_1toN_20261217.json")}
    add("latMatchOneToN", num(match[100000]["median_search_us"] / 1000, 1), "analysis/results/match_1toN_20261217.json")
    add("latMatchPerCmp", num(match[100000]["us_per_comparison"], 2), "analysis/results/match_1toN_20261217.json")
    add("tplBytes", str(match[100000]["gallery_bytes"] // 100000), "analysis/results/match_1toN_20261217.json")

    # Face verifier on LFW (V1 demo code, V1b central face, V2 full chain): Table tab:verify and the text after it
    v1, v1b, v2 = (load(f"seminar2/lanes/minh/{k}/summary.json") for k in ("v1", "v1b", "v2"))
    src = "minh/v1, v1b, v2 summary.json"

    def ci(x, lo_hi):
        return f"{num(x * 100)} ({num(lo_hi[0] * 100)}; {num(lo_hi[1] * 100)})"
    add("ch5-results.tex:FMR", f"FMR tại ngưỡng 0,70 & {ci(v1['fmr'], v1['fmr_ci'])} & {ci(v1b['fmr'], v1b['fmr_ci'])}", src)
    add("ch5-results.tex:FNMR", f"FNMR tại ngưỡng 0,70 & {ci(v1['fnmr'], v1['fnmr_ci'])} & {ci(v1b['fnmr'], v1b['fnmr_ci'])}", src)
    add("ch5-results.tex:EER", f"EER & {num(v1['eer'] * 100)} & {num(v1b['eer'] * 100)}", src)
    add("ch5-results.tex:TAR1", f"TAR tại FAR 1\\% & {num(v1['cv']['0.01']['tar_mean'] * 100)} & {num(v1b['cv']['0.01']['tar_mean'] * 100)}", src)
    add("ch5-results.tex:TAR01", f"TAR tại FAR 0,1\\% & {num(v1['cv']['0.001']['tar_mean'] * 100)} & {num(v1b['cv']['0.001']['tar_mean'] * 100)}", src)
    add("ch5-results.tex:chain", f"chấp nhận {num(v2['gen_accept'] / v2['genuine'] * 100, 1)}\\% cặp", src)
    add("ch5-results.tex:padbpcer", f"chặn nhầm {num(v2['pad_bpcer'] * 100, 1)}\\% ảnh người thật", src)

    # Batch dependence of SIM (H3 measurement on E1 seed 2022) as written in ch2
    q3 = load("seminar2/lanes/minh/h2q3_audit/audit/h2_q3.json")["models"]["fsl_official"]["q3_batch"]
    add("ch2-assessment.tex:q3", f"đổi tới {num(q3['max_abs_diff'], 3)} giữa lô 96 và lô 1 (trung bình {num(q3['mean_abs_diff'], 3)}, tương quan hạng {num(q3['spearman'], 2)})",
        "minh/h2q3_audit/audit/h2_q3.json")
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", help="write the result table to this Markdown file")
    args = ap.parse_args()
    mac = macros()
    chapters = {p.name: p.read_text(encoding="utf-8") for p in REPORT.glob("*.tex")}
    rows, bad = [], 0
    for key, expected, src in checks():
        if ":" in key:  # literal text that must appear in a chapter
            fname, label = key.split(":", 1)
            ok = expected in chapters[fname]
            shown = expected if ok else "(not found in chapter)"
            where = f"{fname} ({label})"
        else:
            shown = mac.get(key, "(macro missing)")
            ok = shown.strip() == expected
            where = f"\\{key}"
        bad += not ok
        rows.append((where, shown, expected, src, "khớp" if ok else "LỆCH"))
    width = max(len(r[0]) for r in rows)
    for r in rows:
        print(f"{r[4]:5} {r[0]:<{width}}  report={r[1]!s:<34} recomputed={r[2]}")
    print(f"\n{len(rows) - bad}/{len(rows)} khớp")
    if args.md:
        lines = ["| Vị trí | Trong báo cáo | Tính lại từ nguồn | Nguồn | Kết luận |", "|---|---|---|---|---|"]
        esc = lambda s: s.replace("|", "\\|")
        lines += [f"| `{esc(a)}` | {esc(b)} | {esc(c)} | `{esc(d)}` | {e} |" for a, b, c, d, e in rows]
        Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
