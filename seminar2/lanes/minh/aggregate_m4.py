"""M4 aggregation for Minh's E1 runs, adapted from lane Kiet's key-paired aggregator.

Requires all six registered runs and both cross-domain endpoints. Pairs samples by
source, attack type, subject, and file for Unidata/Axon; by class and file for NUAA.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.eval.metrics import paired_cluster_bootstrap_ci, roc_auc_exact  # noqa: E402

VIDEO_EXT = {"mp4", "mov", "3gp", "avi"}
SPLITS = ("test", "crossdata_unidata_axon", "crossdata_nuaa")
STRATA = ("all", "image_only", "video_only")
# Two-sided 97.5 % Student t quantiles, df = n_seeds - 1 (scipy not needed).
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _ext(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def item_key(split: str, r: dict[str, Any]) -> str:
    if split == "crossdata_unidata_axon":
        # The same person and file name appear under several attack folders (e.g. cut-out and A4
        # print of one subject), so the attack type is part of the key.
        return f"{r.get('source', '')}|{r['type']}|{r.get('id', '')}|{r['file']}"
    return f"{r['type']}|{r['file']}"


def load_split(preds: dict[str, Any], split: str, checkpoint: str) -> dict[str, tuple[int, float, str]] | None:
    """Return {key: (label spoof=1, spoof score, format)} for one run and split."""
    if split == "test":
        blob = preds.get(checkpoint, {}).get("test")
        if not blob:
            return None
        # In-domain test predictions carry no file names; the split is fixed by split_seed and the
        # loader order, so the position is the key (checked by the label vector below).
        return {str(i): (int(y), float(s), "image") for i, (y, s) in enumerate(zip(blob["y"], blob["scores"]))}
    items = preds.get(split)
    if not items:
        return None
    out: dict[str, tuple[int, float, str]] = {}
    seen: dict[str, int] = {}
    for r in items:
        k = item_key(split, r)
        if k in seen:
            # Axon 3D mannequin has two folders with the same file names (10 pairs, 137 items in all);
            # all runs enumerate the same ordered list (checked 2026-12-20), so the n-th repeat pairs with the n-th repeat.
            seen[k] += 1
            k = f"{k}#{seen[k]}"
        else:
            seen[k] = 0
        if k in out:
            raise ValueError(f"duplicate key {k} in {split}")
        fmt = "video" if _ext(r["file"]) in VIDEO_EXT else "image"
        out[k] = (0 if r["type"] == "live" else 1, float(r["scores"][checkpoint]), fmt)
    return out


def load_runs(run_dirs: Sequence[Path]) -> dict[str, dict[int, Path]]:
    by_tag: dict[str, dict[int, Path]] = defaultdict(dict)
    for d in run_dirs:
        res_p, pred_p = d / "results.json", d / "predictions.json.gz"
        if not (res_p.exists() and pred_p.exists()):
            raise FileNotFoundError(f"results.json or predictions.json.gz missing: {d}")
        res = json.loads(res_p.read_text(encoding="utf-8"))
        expected_base = "fsl_official" if res["model"] == "fsl_official" else "erm"
        if (res["base_model"] != expected_base or res["steps"] != 4000 or res["split_seed"] != 2022 or
                res["fta"]["box_key_count"] != 103797 or res["device"] != "cuda" or
                res["primary_checkpoint"] != "final"):
            raise ValueError(f"E1 protocol mismatch: {d}")
        seed = int(res["seed"])
        if seed in by_tag[res["model"]]:
            raise ValueError(f"two runs for {res['model']} seed {seed}")
        by_tag[res["model"]][seed] = d
    return by_tag


def _read_preds(d: Path) -> dict[str, Any]:
    with gzip.open(d / "predictions.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def compare(ctrl: dict[int, dict], arm: dict[int, dict], stratum: str, n_boot: int) -> dict[str, Any] | None:
    seeds = sorted(set(ctrl) & set(arm))
    if not seeds:
        return None
    sample_sets = [set(ctrl[s]) for s in seeds] + [set(arm[s]) for s in seeds]
    if any(x != sample_sets[0] for x in sample_sets):
        raise ValueError("different evaluation samples across paired runs")
    keys = sorted(sample_sets[0])
    ref = ctrl[seeds[0]]
    for s in seeds:  # labels must agree across every run for the same key
        for k in keys:
            if ctrl[s][k][0] != ref[k][0] or arm[s][k][0] != ref[k][0]:
                raise ValueError(f"label mismatch on {k}")
    if stratum != "all":
        want = stratum.split("_")[0]
        keys = [k for k in keys if ref[k][2] == want]
    y = [ref[k][0] for k in keys]
    if len(set(y)) < 2:
        return None
    out = paired_cluster_bootstrap_ci(
        y,
        [[arm[s][k][1] for k in keys] for s in seeds],
        [[ctrl[s][k][1] for k in keys] for s in seeds],
        n_boot=n_boot,
        seed=0,
    )
    d = out["per_seed_diff"]
    if 2 <= len(d) <= 11:
        m, sd = stats.mean(d), stats.stdev(d)
        h = T975[len(d) - 1] * sd / len(d) ** 0.5
        out["ci95_diff_t"] = [m - h, m + h]
    else:
        out["ci95_diff_t"] = None
    out.update(seeds=seeds, n_live=y.count(0), n_spoof=y.count(1), n_dropped_unpaired=0)
    return out


def verdict(ci: Sequence[float], ci_t: Sequence[float] | None = None) -> str:
    """A difference is claimed only when every given CI excludes 0 on the same side.

    With one seed there is no t interval and the bootstrap CI only reflects image noise, so the
    verdict is marked as not decidable (run-to-run noise unknown)."""
    if ci_t is None:
        return "one seed: not decidable"
    if ci[1] < 0 and ci_t[1] < 0:
        return "FSL lower AUC"
    if ci[0] > 0 and ci_t[0] > 0:
        return "FSL higher AUC"
    return "no detectable difference"


def aggregate(run_dirs: Sequence[Path], control: str, checkpoint: str, n_boot: int) -> dict[str, Any]:
    if control != "erm":
        raise ValueError("M4 contrast is fixed as fsl_official minus erm")
    by_tag = load_runs(run_dirs)
    if set(by_tag) != {"erm", "fsl_official"} or any(set(v) != {2022, 2023, 2024} for v in by_tag.values()):
        raise ValueError(f"need exact E1 models and seeds; found { {t: sorted(v) for t, v in by_tag.items()} }")
    data: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for tag, seeds in by_tag.items():
        for seed, d in seeds.items():
            preds = _read_preds(d)
            for split in SPLITS:
                sp = load_split(preds, split, checkpoint)
                if sp is None:
                    raise ValueError(f"missing {split} predictions: {d}")
                data[split][tag][seed] = sp
    summary: dict[str, Any] = {"checkpoint": checkpoint, "control": control, "n_boot": n_boot, "per_config": {}, "paired": {}}
    for tag in sorted(by_tag):
        row = {}
        for split in SPLITS:
            aucs, hters, worst_apcers = [], [], []
            for seed in sorted(data[split][tag]):
                sp = data[split][tag][seed]
                ks = sorted(sp)
                auc = roc_auc_exact([sp[k][0] for k in ks], [sp[k][1] for k in ks])
                res = json.loads((by_tag[tag][seed] / "results.json").read_text(encoding="utf-8"))
                rep = (res["checkpoints"][checkpoint][f"{split}_report"] if split == "test" else
                       res[split]["reports"][checkpoint]["at_dev_threshold"])
                if abs(auc - float(rep["auc"])) > 0.00015:
                    raise ValueError(f"AUC disagrees with results.json: {tag} {seed} {split}")
                aucs.append(auc)
                hters.append(float(rep["hter"]))
                worst_apcers.append(float(rep["iso_30107_3"]["worst_case_apcer"]))
            if aucs:
                row[split] = {"auc_per_seed": [round(a, 4) for a in aucs], "auc_mean": round(stats.mean(aucs), 4),
                              "auc_sd": round(stats.stdev(aucs), 4) if len(aucs) > 1 else None,
                              "hter_per_seed": hters, "hter_mean": stats.mean(hters), "hter_sd": stats.stdev(hters),
                              "worst_apcer_per_seed": worst_apcers,
                              "worst_apcer_mean": stats.mean(worst_apcers),
                              "worst_apcer_sd": stats.stdev(worst_apcers)}
        summary["per_config"][tag] = row
    for tag in sorted(by_tag):
        if tag == control:
            continue
        for split in SPLITS:
            strata = STRATA if split == "crossdata_unidata_axon" else ("all",)
            for st in strata:
                c = compare(data[split].get(control, {}), data[split].get(tag, {}), st, n_boot)
                if c is None:
                    continue
                c["verdict"] = verdict(c["ci95_diff"], c["ci95_diff_t"])
                summary["paired"][f"{tag}_minus_{control}|{split}|{st}"] = c
    return summary


def to_markdown(s: dict[str, Any]) -> str:
    lines = [f"# M4: FSL official minus ERM (checkpoint `{s['checkpoint']}`)", "",
             "Primary: Unidata/Axon and NUAA cross-domain AUC. SynthASpoof test is secondary. Three seeds (2022–2024), 4,000 steps each; thresholds are selected on SynthASpoof dev.", "",
             "AUC difference X - control, 95% two-level paired bootstrap (seed + image), "
             f"{s['n_boot']} draws, samples paired by key. Positive = FSL has higher AUC.", "",
             "A difference is claimed only when both the bootstrap CI and the paired t CI over seeds exclude 0.", "",
             "| Comparison | Split | Stratum | Seeds | Live/Spoof | Per-seed diff | Mean diff | 95% CI bootstrap | 95% CI t | Verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in s["paired"].items():
        comp, split, st = key.split("|")
        pd = ", ".join(f"{x:+.3f}" for x in c["per_seed_diff"])
        lo, hi = c["ci95_diff"]
        tci = "-" if c["ci95_diff_t"] is None else "[{:+.4f}, {:+.4f}]".format(*c["ci95_diff_t"])
        lines.append(f"| {comp} | {split} | {st} | {len(c['seeds'])} | {c['n_live']}/{c['n_spoof']} | {pd} | "
                     f"{c['mean_diff']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {tci} | {c['verdict']} |")
    lines += ["", "Per-configuration AUC (mean ± SD over seeds):", "", "| Config | " + " | ".join(SPLITS) + " |",
              "|---|" + "---|" * len(SPLITS)]
    for tag, row in s["per_config"].items():
        cells = []
        for split in SPLITS:
            r = row.get(split)
            cells.append("-" if r is None else f"{r['auc_mean']:.4f}" + ("" if r["auc_sd"] is None else f" ± {r['auc_sd']:.4f}"))
        lines.append(f"| {tag} | " + " | ".join(cells) + " |")
    lines += ["", "HTER and worst-case APCER at the dev-selected threshold (mean ± SD):", "",
              "| Model | Split | HTER | Worst-case APCER |", "|---|---|---:|---:|"]
    for tag, row in s["per_config"].items():
        for split in SPLITS:
            r = row[split]
            lines.append(f"| {tag} | {split} | {r['hter_mean']:.4f} ± {r['hter_sd']:.4f} | "
                         f"{r['worst_apcer_mean']:.4f} ± {r['worst_apcer_sd']:.4f} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dirs", nargs="*", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--control", default="erm")
    ap.add_argument("--checkpoint", default="final", choices=["final", "best_dev"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--md-out", type=Path)
    a = ap.parse_args(argv)
    if not a.run_dirs and a.root is None:
        ap.error("provide run_dirs or --root")
    run_dirs = a.run_dirs or [a.root / f"s{seed}" / f"{model}_s{seed}"
                              for seed in (2022, 2023, 2024) for model in ("fsl_official", "erm")]
    s = aggregate(run_dirs, a.control, a.checkpoint, a.n_boot)
    md = to_markdown(s)
    print(md)
    if a.json_out:
        a.json_out.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.md_out:
        a.md_out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
