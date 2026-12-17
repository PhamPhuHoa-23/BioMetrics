"""N2: Re-evaluate all 30 NUAA checkpoints on NUAA test (9,123 imgs) and Unidata/Axon (137 items)
using the unified `seminar2/eval/metrics.py` evaluator and official `docs/UniDefense` code.

What this script verifies and outputs into `--out-dir` (default: `seminar2/lanes/nguyen/reproduce_crossdata`):
  1. Loads all 30 checkpoints from `--ckpt-dir` (GitHub Release `checkpoints-nuaa-20261113`,
     verified against `SHA256SUMS.txt` if present):
       - 12 FSL (6 seeds x {best, final})
       - 12 ResNet-18 ERM (6 seeds x {best, final})
       -  6 FSL K=4 (3 seeds x {best, final})
  2. Runs official-model inference on NUAA `Detectedface` (`--nuaa-dir`):
       - Verifies batched per-sample SIM equivalence (`max_abs_diff < 1e-5`) vs raw `batch_size=1`
         `docs/UniDefense/model/fsl.py` forward before full scoring.
       - Selects each checkpoint's non-test operating threshold via EER on NUAA `train`
         (`select_dev_threshold`; note: official NUAA defines only `train` and `test`, no `dev` split,
         and subjects `0001..0009` overlap between `train` and `test`).
       - Evaluates every checkpoint with `seminar2/eval/metrics.py` on:
           (a) Official NUAA `test` full (`9,123` images = `3,362` live + `5,761` print spoof),
           (b) Strictly unseen-subject NUAA `test` (`0010..0016`, zero subject overlap with `train`),
           at both per-checkpoint `train_eer` threshold and fixed `0.5` (+ optimistic `test_eer`).
       - Cross-checks `fsl_nuaa_best_s2022` against `seminar2/results/democheck_20261112/demo_check.json`.
  3. Re-evaluates all 30 checkpoints on Unidata/Axon (`137` real-world samples) from
     `seminar2/results/crossdata_allseeds_20261113/crossdata_results.json` via `eval/metrics.py` at:
       - Fixed `0.5` (direct parity check against `RESULTS.md` and `bootstrap_ci.json`), and
       - Each checkpoint's own NUAA `train_eer` threshold (full ISO/IEC 30107-3 breakdown:
         HTER, BPCER, worst-case APCER, ISO-ACER, TAR@FAR 5%/1%, BPCER@APCER 5%/1%).
     Also computes 2-level paired cluster bootstrap CIs and a media-format confound check
     (`live_selfie` vs `live_video` and within-source `unidata_antispoofing` `.mp4`-only AUC).

Usage:
  python seminar2/lanes/nguyen/eval_nuaa_and_crossdata.py \
      --ckpt-dir path/to/nuaa_ckpts \
      --nuaa-dir path/to/Detectedface
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics as stats
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.stats import rankdata
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.eval.metrics import (  # noqa: E402
    evaluate_predictions,
    paired_cluster_bootstrap_ci,
    select_dev_threshold,
)

# Exact mapping from Release `checkpoints-nuaa-20261113` filenames to model IDs in crossdata_results.json
CKPT_MAP: list[tuple[str, str, str, int, str, int]] = [
    # (model_id, release_filename, arch, mc_steps, arm, seed)
    ("fsl_nuaa_best_s2022", "v2_fsl_best_s2022.bin", "fsl", 3, "fsl_best", 2022),
    ("fsl_nuaa_final_s2022", "v2_fsl_final_s2022.bin", "fsl", 3, "fsl_final", 2022),
    *[
        (f"fsl_nuaa_{kind}_s{s}", f"seeds_fsl_{kind}_s{s}.bin", "fsl", 3, f"fsl_{kind}", s)
        for kind in ("best", "final")
        for s in (2025, 2026, 2027, 2028, 2029)
    ],
    ("erm_nuaa_best_s2022", "v2_erm_best_s2022.bin", "erm", 0, "erm_best", 2022),
    ("erm_nuaa_final_s2022", "v2_erm_final_s2022.bin", "erm", 0, "erm_final", 2022),
    *[
        (f"erm_nuaa_{kind}_s{s}", f"seeds_erm_{kind}_s{s}.bin", "erm", 0, f"erm_{kind}", s)
        for kind in ("best", "final")
        for s in (2025, 2026, 2027, 2028, 2029)
    ],
    *[
        (f"fslk4_nuaa_{kind}_s{s}", f"fslk4_{kind}_s{s}.bin", "fsl", 4, f"fslk4_{kind}", s)
        for kind in ("best", "final")
        for s in (2022, 2023, 2024)
    ],
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_release_sha256(ckpt_dir: Path) -> dict[str, Any]:
    sums_path = ckpt_dir / "SHA256SUMS.txt"
    if not sums_path.is_file():
        return {"checked": 0, "matched": 0, "status": "no_sha256sums_file"}
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            expected[parts[-1].lstrip("*")] = parts[0].lower()
    matched = 0
    mismatches: list[str] = []
    for _, fname, *_ in CKPT_MAP:
        want = expected.get(fname)
        p = ckpt_dir / fname
        if not p.is_file():
            mismatches.append(f"MISSING:{fname}")
        elif want and _sha256_file(p) != want:
            mismatches.append(f"SHA_MISMATCH:{fname}")
        else:
            matched += 1
    if mismatches:
        raise RuntimeError(f"Checkpoint integrity failure: {mismatches}")
    return {"checked": len(CKPT_MAP), "matched": matched, "status": "PASS"}


def load_nuaa_split(nuaa_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Preload NUAA Detectedface split into uint8 RGB (N, 256, 256, 3) + labels + subject IDs."""
    entries: list[tuple[Path, int, str, str]] = []
    for lbl, (prefix, subdir) in enumerate((("client", "ClientFace"), ("imposter", "ImposterFace"))):
        list_path = nuaa_dir / f"{prefix}_{split}_face.txt"
        if not list_path.is_file():
            raise FileNotFoundError(f"Missing NUAA list: {list_path}")
        for line in list_path.read_text(encoding="latin-1").splitlines():
            toks = line.strip().split()
            if not toks:
                continue
            rel = toks[0].replace("\\", "/")
            img_path = nuaa_dir / subdir / rel
            if not img_path.is_file():
                img_path = nuaa_dir / rel
            entries.append((img_path, lbl, rel.split("/")[0], f"{subdir}/{rel}"))

    def _read_one(item: tuple[Path, int, str, str]) -> np.ndarray:
        bgr = cv2.imread(str(item[0]))
        if bgr is None:
            raise RuntimeError(f"Failed to read NUAA image: {item[0]}")
        return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (256, 256))

    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs = list(ex.map(_read_one, entries))
    labels = np.asarray([e[1] for e in entries], dtype=np.int64)
    subjects = [e[2] for e in entries]
    rel_paths = [e[3] for e in entries]
    return np.stack(imgs, axis=0), labels, subjects, rel_paths


def _roc_auc_rankdata(y: np.ndarray, s: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC via scipy.stats.rankdata (identical to metrics.roc_auc_exact)."""
    ranks = rankdata(s, method="average")
    pos = y == 1
    n_pos = float(pos.sum())
    n_neg = float(len(y) - n_pos)
    u = float(ranks[pos].sum()) - n_pos * (n_pos + 1.0) / 2.0
    return float(u / (n_pos * n_neg))


def fast_paired_cluster_bootstrap_ci(
    y_true: np.ndarray,
    scores_a_by_seed: Sequence[np.ndarray],
    scores_b_by_seed: Sequence[np.ndarray],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Two-level (seed + sample) paired bootstrap CI matching `metrics.paired_cluster_bootstrap_ci`."""
    sa = np.stack(scores_a_by_seed, axis=0)
    sb = np.stack(scores_b_by_seed, axis=0)
    n_seeds, n_items = sa.shape
    per_seed_a = [_roc_auc_rankdata(y_true, sa[i]) for i in range(n_seeds)]
    per_seed_b = [_roc_auc_rankdata(y_true, sb[i]) for i in range(n_seeds)]
    per_seed_diff = [a - b for a, b in zip(per_seed_a, per_seed_b)]

    rng = np.random.default_rng(seed)
    boot_diffs: list[float] = []
    boot_a: list[float] = []
    boot_b: list[float] = []
    for _ in range(n_boot):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        i_idx = rng.integers(0, n_items, size=n_items)
        yb = y_true[i_idx]
        if yb.min() == yb.max():
            continue
        ma = float(np.mean([_roc_auc_rankdata(yb, sa[k, i_idx]) for k in s_idx]))
        mb = float(np.mean([_roc_auc_rankdata(yb, sb[k, i_idx]) for k in s_idx]))
        boot_a.append(ma)
        boot_b.append(mb)
        boot_diffs.append(ma - mb)

    lo, hi = np.quantile(boot_diffs, [0.025, 0.975])
    lo_a, hi_a = np.quantile(boot_a, [0.025, 0.975])
    lo_b, hi_b = np.quantile(boot_b, [0.025, 0.975])
    return {
        "n_seeds": int(n_seeds),
        "n_items": int(n_items),
        "n_boot_valid": int(len(boot_diffs)),
        "per_seed_auc_a": per_seed_a,
        "per_seed_auc_b": per_seed_b,
        "per_seed_diff": per_seed_diff,
        "mean_auc_a": float(np.mean(per_seed_a)),
        "sd_auc_a": float(np.std(per_seed_a, ddof=1)) if n_seeds > 1 else 0.0,
        "ci95_auc_a": [float(lo_a), float(hi_a)],
        "mean_auc_b": float(np.mean(per_seed_b)),
        "sd_auc_b": float(np.std(per_seed_b, ddof=1)) if n_seeds > 1 else 0.0,
        "ci95_auc_b": [float(lo_b), float(hi_b)],
        "mean_diff": float(np.mean(per_seed_diff)),
        "ci95_diff": [float(lo), float(hi)],
        "wins_a_over_b": int(sum(1 for d in per_seed_diff if d > 0.0)),
        "significant_95": bool((lo > 0.0) or (hi < 0.0)),
    }


def load_official_fsl(unidefense_repo: Path, ckpt_path: Path, mc_steps: int, device: torch.device) -> nn.Module:
    if str(unidefense_repo) not in sys.path:
        sys.path.insert(0, str(unidefense_repo))
    from model.fsl import FSL  # type: ignore

    m = FSL(
        num_classes=2,
        mid_depth=256,
        drop_rate=0.5,
        freq_norm="ortho",
        patch_size=16,
        mc_steps=mc_steps,
        pretrained=None,
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    m.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    return m.eval().to(device)


def load_official_erm(ckpt_path: Path, device: torch.device) -> nn.Module:
    net = torchvision.models.resnet18(weights=None)
    net.fc = nn.Linear(512, 2)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    return net.eval().to(device)


@torch.no_grad()
def fsl_forward_bs1_exact_batched(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Exact batch_size=1 semantics of official `docs/UniDefense/model/fsl.py` executed in batches.

    In eval mode, every module in `FSL` is sample-independent EXCEPT `attention_corr` line 256
    (`style_resi / style_resi.max()`), which takes the batch-global max when `N > 1`. Using
    `style_resi.amax(dim=-1, keepdim=True)` matches `batch_size=1` official `infer.spoof_prob`
    to <1e-6 while preserving full GPU throughput.
    """
    _, ext_feat2, ext_feat3 = model.extractor(x)
    dec_feat1 = model.dec_block1(ext_feat3)

    mid_ext_ds = F.interpolate(ext_feat2, size=ext_feat3.shape[-2:], mode="bilinear", align_corners=True)
    mid_rec_ds = F.interpolate(dec_feat1, size=ext_feat3.shape[-2:], mode="bilinear", align_corners=True)
    mid_ext_freq = model.spat2freq(model.theta(mid_ext_ds))
    mid_rec_freq = model.spat2freq(model.phi(mid_rec_ds))
    style_resi = torch.abs(mid_ext_freq - mid_rec_freq).mean(dim=[-2, -1])
    style_resi = torch.softmax(style_resi, dim=-1)
    style_resi = style_resi / style_resi.amax(dim=-1, keepdim=True)
    corr = 1.0 - style_resi

    att_feat = model.attention_head(corr, ext_feat3)
    emb = model.emb_block2(model.emb_block1(att_feat))
    emb = F.adaptive_avg_pool2d(emb, 1).flatten(1)
    bot = model.dropout(model.act(model.bottleneck(emb)))
    return model.classifier(bot)


@torch.no_grad()
def score_images(
    model: nn.Module,
    arch: str,
    imgs_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    n = imgs_u8.shape[0]
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        chunk = imgs_u8[start : start + batch_size]
        x = torch.from_numpy(chunk).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
        x = (x / 255.0 - 0.5) / 0.5
        logits = fsl_forward_bs1_exact_batched(model, x) if arch == "fsl" else model(x)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        out[start : start + len(probs)] = probs
    return out


def _ms(xs: Sequence[float]) -> dict[str, float]:
    vals = [float(v) for v in xs]
    return {
        "mean": round(stats.mean(vals), 4),
        "sd": round(stats.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="N2: Re-evaluate 30 NUAA checkpoints on NUAA test & Unidata/Axon.")
    ap.add_argument("--ckpt-dir", type=Path, required=True, help="Directory containing 30 .bin checkpoints")
    ap.add_argument("--nuaa-dir", type=Path, required=True, help="Directory containing NUAA Detectedface lists & images")
    ap.add_argument("--unidefense-repo", type=Path, default=REPO_ROOT / "docs" / "UniDefense")
    ap.add_argument(
        "--crossdata-json",
        type=Path,
        default=REPO_ROOT / "seminar2" / "results" / "crossdata_allseeds_20261113" / "crossdata_results.json",
    )
    ap.add_argument(
        "--democheck-json",
        type=Path,
        default=REPO_ROOT / "seminar2" / "results" / "democheck_20261112" / "demo_check.json",
    )
    ap.add_argument(
        "--old-bootstrap-json",
        type=Path,
        default=REPO_ROOT / "seminar2" / "results" / "crossdata_allseeds_20261113" / "bootstrap_ci.json",
    )
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "seminar2" / "lanes" / "nguyen" / "reproduce_crossdata")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[N2] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)

    sha_info = verify_release_sha256(args.ckpt_dir)
    print(f"[N2] checkpoint SHA-256 verification: {sha_info}", flush=True)

    # 1. Load NUAA train & test splits once into RAM
    t_load = time.perf_counter()
    tr_imgs, tr_y, tr_subjs, _ = load_nuaa_split(args.nuaa_dir, "train")
    te_imgs, te_y, te_subjs, _ = load_nuaa_split(args.nuaa_dir, "test")
    tr_subj_set = set(tr_subjs)
    te_client_subjs = sorted({s for s, y in zip(te_subjs, te_y.tolist()) if y == 0})
    te_imposter_subjs = sorted({s for s, y in zip(te_subjs, te_y.tolist()) if y == 1})
    overlap_client = sorted(tr_subj_set & set(te_client_subjs))
    overlap_imposter = sorted(tr_subj_set & set(te_imposter_subjs))
    unseen_mask = np.asarray([s not in tr_subj_set for s in te_subjs], dtype=bool)
    te_unseen_y = te_y[unseen_mask]
    nuaa_audit = {
        "train_total": int(len(tr_y)),
        "train_live": int((tr_y == 0).sum()),
        "train_spoof": int((tr_y == 1).sum()),
        "train_subjects": sorted(tr_subj_set),
        "test_total": int(len(te_y)),
        "test_live": int((te_y == 0).sum()),
        "test_spoof": int((te_y == 1).sum()),
        "test_client_subjects": te_client_subjs,
        "test_imposter_subjects": te_imposter_subjs,
        "overlap_client_subjects": overlap_client,
        "overlap_imposter_subjects": overlap_imposter,
        "unseen_test_total": int(unseen_mask.sum()),
        "unseen_test_live": int((te_unseen_y == 0).sum()),
        "unseen_test_spoof": int((te_unseen_y == 1).sum()),
        "note": "Official NUAA has no dev split; train EER is used as non-test threshold, and subjects 0001..0009 overlap between train and test.",
    }
    print(
        f"[N2] Loaded NUAA in {time.perf_counter() - t_load:.1f}s: "
        f"train={len(tr_y)} ({len(tr_subj_set)} IDs), test={len(te_y)}, "
        f"overlap client={overlap_client}, overlap imposter={len(overlap_imposter)}/9, "
        f"unseen_test={int(unseen_mask.sum())} ({int((te_unseen_y == 0).sum())} live, {int((te_unseen_y == 1).sum())} spoof)",
        flush=True,
    )

    # 2. Score all 30 checkpoints on NUAA train & test
    bs1_equivalence_max_diff: float | None = None
    nuaa_per_model: dict[str, Any] = {}
    nuaa_scores_by_arm: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    nuaa_train_thr_map: dict[str, float] = {}
    te_types = ["live" if y == 0 else "print_nuaa" for y in te_y.tolist()]
    te_unseen_types = ["live" if y == 0 else "print_nuaa" for y in te_unseen_y.tolist()]

    for idx, (mid, fname, arch, mc_steps, arm, seed) in enumerate(CKPT_MAP, 1):
        ckpt_p = args.ckpt_dir / fname
        model = (
            load_official_fsl(args.unidefense_repo, ckpt_p, mc_steps, device)
            if arch == "fsl"
            else load_official_erm(ckpt_p, device)
        )

        # Verify exact batch_size=1 equivalence on the first FSL checkpoint (8 test images)
        if arch == "fsl" and bs1_equivalence_max_diff is None:
            sample_x = torch.from_numpy(te_imgs[:8]).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
            sample_x = (sample_x / 255.0 - 0.5) / 0.5
            with torch.no_grad():
                batched_p = torch.softmax(fsl_forward_bs1_exact_batched(model, sample_x), dim=1)[:, 1].cpu().numpy()
                raw_p = np.array(
                    [torch.softmax(model(sample_x[i : i + 1])["cls_out"], dim=1)[0, 1].item() for i in range(8)],
                    dtype=np.float64,
                )
            bs1_equivalence_max_diff = float(np.max(np.abs(batched_p - raw_p)))
            assert bs1_equivalence_max_diff < 1e-5, f"Batched FSL diverged from bs=1: {bs1_equivalence_max_diff}"
            print(f"[N2] Verified batched FSL == official bs=1: max_abs_diff={bs1_equivalence_max_diff:.2e} PASS", flush=True)

        tr_scores = score_images(model, arch, tr_imgs, device, batch_size=args.batch_size)
        te_scores = score_images(model, arch, te_imgs, device, batch_size=args.batch_size)
        sel = select_dev_threshold(tr_y, tr_scores, criterion="eer", score_is_spoof=True)
        thr_tr = float(sel["threshold"])
        nuaa_train_thr_map[mid] = thr_tr
        nuaa_scores_by_arm[arm][seed] = te_scores

        rep_tr = evaluate_predictions(
            tr_y, tr_scores, threshold=thr_tr, threshold_source="nuaa_train_eer",
            score_is_spoof=True, include_optimistic_test_eer=False,
        )
        rep_te_tr = evaluate_predictions(
            te_y, te_scores, threshold=thr_tr, threshold_source="nuaa_train_eer",
            attack_types=te_types, score_is_spoof=True, include_optimistic_test_eer=True,
        )
        rep_te_05 = evaluate_predictions(
            te_y, te_scores, threshold=0.5, threshold_source="fixed_0.5",
            attack_types=te_types, score_is_spoof=True, include_optimistic_test_eer=False,
        )
        rep_unseen_tr = evaluate_predictions(
            te_unseen_y, te_scores[unseen_mask], threshold=thr_tr, threshold_source="nuaa_train_eer",
            attack_types=te_unseen_types, score_is_spoof=True, include_optimistic_test_eer=False,
        )
        rep_unseen_05 = evaluate_predictions(
            te_unseen_y, te_scores[unseen_mask], threshold=0.5, threshold_source="fixed_0.5",
            attack_types=te_unseen_types, score_is_spoof=True, include_optimistic_test_eer=False,
        )

        nuaa_per_model[mid] = {
            "release_file": fname,
            "arch": arch,
            "arm": arm,
            "seed": seed,
            "train_eer_threshold": thr_tr,
            "train_auc": rep_tr["auc"],
            "test_at_train_eer": rep_te_tr,
            "test_at_0.5": rep_te_05,
            "unseen_test_at_train_eer": rep_unseen_tr,
            "unseen_test_at_0.5": rep_unseen_05,
        }
        print(
            f"  [{idx:02d}/30] {mid:<24} thr_tr={thr_tr:.4f} | "
            f"NUAA test AUC={rep_te_tr['auc']:.4f} HTER@tr={rep_te_tr['hter']*100:.2f}% "
            f"HTER@0.5={rep_te_05['hter']*100:.2f}% | unseen AUC={rep_unseen_tr['auc']:.4f}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Verify demo_check.json (2026-11-12) against v1_fsl_best_s2022.bin (exact source of demo_check.json)
    # and document the separate v2_fsl_best_s2022.bin (2026-11-14 seed/optimizer fix)
    demo_ref = json.loads(args.democheck_json.read_text(encoding="utf-8"))
    fsl22_v2 = nuaa_per_model["fsl_nuaa_best_s2022"]
    v1_path = args.ckpt_dir / "v1_fsl_best_s2022.bin"
    demo_parity: dict[str, Any] = {
        "ref_source": "seminar2/results/democheck_20261112/demo_check.json (evaluated v1_fsl_best_s2022.bin on 2026-11-12)",
        "ref_auc": demo_ref["test_at_train_thr"]["auc"],
        "ref_train_thr": demo_ref["threshold_from_train_eer"],
        "ref_hter_at_05": demo_ref["test_at_0.5"]["hter"],
        "ref_hter_at_tr": demo_ref["test_at_train_thr"]["hter"],
        "v2_fsl_best_s2022_auc": fsl22_v2["test_at_train_eer"]["auc"],
        "v2_fsl_best_s2022_hter_at_05": fsl22_v2["test_at_0.5"]["hter"],
    }
    if v1_path.is_file():
        m_v1 = load_official_fsl(args.unidefense_repo, v1_path, 3, device)
        v1_tr = score_images(m_v1, "fsl", tr_imgs, device, batch_size=args.batch_size)
        v1_te = score_images(m_v1, "fsl", te_imgs, device, batch_size=args.batch_size)
        v1_sel = select_dev_threshold(tr_y, v1_tr, criterion="eer", score_is_spoof=True)
        v1_rep_tr = evaluate_predictions(te_y, v1_te, threshold=float(v1_sel["threshold"]), score_is_spoof=True, include_optimistic_test_eer=False)
        v1_rep_05 = evaluate_predictions(te_y, v1_te, threshold=0.5, score_is_spoof=True, include_optimistic_test_eer=False)
        demo_parity.update({
            "v1_new_auc": v1_rep_tr["auc"],
            "diff_auc": abs(demo_ref["test_at_train_thr"]["auc"] - v1_rep_tr["auc"]),
            "v1_new_train_thr": float(v1_sel["threshold"]),
            "v1_new_hter_at_05": v1_rep_05["hter"],
            "diff_hter_at_05": abs(demo_ref["test_at_0.5"]["hter"] - v1_rep_05["hter"]),
            "v1_new_hter_at_tr": v1_rep_tr["hter"],
        })
        del m_v1
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        demo_parity["diff_auc"] = abs(demo_ref["test_at_train_thr"]["auc"] - fsl22_v2["test_at_train_eer"]["auc"])
        demo_parity["diff_hter_at_05"] = abs(demo_ref["test_at_0.5"]["hter"] - fsl22_v2["test_at_0.5"]["hter"])
    print(f"[N2] Parity vs demo_check.json (v1_fsl_best_s2022): diff_auc={demo_parity['diff_auc']:.2e}, diff_hter@0.5={demo_parity['diff_hter_at_05']:.2e}", flush=True)

    # Summarize NUAA arms + fast 2-level paired bootstrap FSL vs ERM (6 seeds)
    nuaa_arms: dict[str, Any] = {}
    for arm in ("fsl_best", "erm_best", "fsl_final", "erm_final", "fslk4_best", "fslk4_final"):
        entries = [v for v in nuaa_per_model.values() if v["arm"] == arm]
        entries.sort(key=lambda r: r["seed"])
        nuaa_arms[arm] = {
            "n_seeds": len(entries),
            "seeds": [e["seed"] for e in entries],
            "train_eer_thr": _ms([e["train_eer_threshold"] for e in entries]),
            "test_auc": _ms([e["test_at_train_eer"]["auc"] for e in entries]),
            "test_hter_at_train_eer": _ms([e["test_at_train_eer"]["hter"] for e in entries]),
            "test_apcer_at_train_eer": _ms([e["test_at_train_eer"]["iso_30107_3"]["pooled_apcer"] for e in entries]),
            "test_bpcer_at_train_eer": _ms([e["test_at_train_eer"]["iso_30107_3"]["bpcer"] for e in entries]),
            "test_hter_at_05": _ms([e["test_at_0.5"]["hter"] for e in entries]),
            "test_tar_at_far5": _ms([e["test_at_train_eer"]["tpr_at_fpr_5pct"] for e in entries]),
            "test_tar_at_far1": _ms([e["test_at_train_eer"]["tpr_at_fpr_1pct"] for e in entries]),
            "test_optimistic_eer": _ms([e["test_at_train_eer"]["table1_parity_optimistic"]["test_eer"] for e in entries]),
            "unseen_auc": _ms([e["unseen_test_at_train_eer"]["auc"] for e in entries]),
            "unseen_hter_at_train_eer": _ms([e["unseen_test_at_train_eer"]["hter"] for e in entries]),
            "unseen_hter_at_05": _ms([e["unseen_test_at_0.5"]["hter"] for e in entries]),
        }

    nuaa_paired: dict[str, Any] = {}
    for kind in ("best", "final"):
        seeds_6 = [2022, 2025, 2026, 2027, 2028, 2029]
        f_rows = [nuaa_scores_by_arm[f"fsl_{kind}"][s] for s in seeds_6]
        e_rows = [nuaa_scores_by_arm[f"erm_{kind}"][s] for s in seeds_6]
        nuaa_paired[f"fsl_{kind}_minus_erm_{kind}_full"] = fast_paired_cluster_bootstrap_ci(
            te_y, f_rows, e_rows, n_boot=1000, seed=0
        )
        f_unseen = [nuaa_scores_by_arm[f"fsl_{kind}"][s][unseen_mask] for s in seeds_6]
        e_unseen = [nuaa_scores_by_arm[f"erm_{kind}"][s][unseen_mask] for s in seeds_6]
        nuaa_paired[f"fsl_{kind}_minus_erm_{kind}_unseen"] = fast_paired_cluster_bootstrap_ci(
            te_unseen_y, f_unseen, e_unseen, n_boot=1000, seed=0
        )

    # Save compact NUAA test arm-mean scores + per-seed arrays for N3 plots (gzip JSON)
    nuaa_plot_payload = {
        "y_true": te_y.tolist(),
        "unseen_mask": unseen_mask.tolist(),
        "arms": {
            arm: {
                "seeds": sorted(nuaa_scores_by_arm[arm]),
                "mean_scores": np.mean([nuaa_scores_by_arm[arm][s] for s in sorted(nuaa_scores_by_arm[arm])], axis=0).round(6).tolist(),
                "per_seed": {str(s): nuaa_scores_by_arm[arm][s].round(5).tolist() for s in sorted(nuaa_scores_by_arm[arm])},
                "mean_train_thr": round(float(stats.mean(nuaa_train_thr_map[f"{arm.split('_')[0]}_nuaa_{arm.split('_')[1]}_s{s}"] for s in sorted(nuaa_scores_by_arm[arm]))), 6),
            }
            for arm in ("fsl_best", "erm_best", "fsl_final", "erm_final")
        },
    }
    with gzip.open(args.out_dir / "nuaa_plot_scores.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(nuaa_plot_payload, fh, separators=(",", ":"))

    nuaa_out = {
        "device": str(device),
        "sha256_verification": sha_info,
        "bs1_equivalence_max_abs_diff": bs1_equivalence_max_diff,
        "demo_check_parity": demo_parity,
        "nuaa_split_audit": nuaa_audit,
        "arms_summary": nuaa_arms,
        "paired_bootstrap": nuaa_paired,
        "per_model": nuaa_per_model,
    }
    (args.out_dir / "nuaa_30ckpt_metrics.json").write_text(
        json.dumps(nuaa_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 3. Re-evaluate ALL 30 checkpoints on Unidata/Axon via `eval/metrics.py`
    cd_raw = json.loads(args.crossdata_json.read_text(encoding="utf-8"))
    cd_items = cd_raw["items"]
    cd_y = [0 if r["type"] == "live" else 1 for r in cd_items]
    cd_types = [str(r["type"]) for r in cd_items]

    old_boot = json.loads(args.old_bootstrap_json.read_text(encoding="utf-8"))
    cd_per_model: dict[str, Any] = {}
    cd_scores_by_arm: dict[str, dict[int, list[float]]] = defaultdict(dict)
    max_auc_diff_vs_old = 0.0
    parity_diffs: list[dict[str, Any]] = []

    for mid, fname, arch, mc_steps, arm, seed in CKPT_MAP:
        sc = [float(r["scores"][mid]) for r in cd_items]
        cd_scores_by_arm[arm][seed] = sc
        thr_tr = nuaa_train_thr_map[mid]

        rep_05 = evaluate_predictions(
            cd_y, sc, threshold=0.5, threshold_source="fixed_0.5",
            attack_types=cd_types, score_is_spoof=True, include_optimistic_test_eer=True,
        )
        rep_tr = evaluate_predictions(
            cd_y, sc, threshold=thr_tr, threshold_source="nuaa_train_eer",
            attack_types=cd_types, score_is_spoof=True, include_optimistic_test_eer=False,
        )
        cd_per_model[mid] = {
            "arm": arm,
            "seed": seed,
            "train_eer_threshold": thr_tr,
            "at_0.5": rep_05,
            "at_nuaa_train_eer": rep_tr,
        }
        # Compare against old bootstrap_ci.json per_model AUCs
        old_m = old_boot["per_model"].get(mid, {})
        if "all_attacks" in old_m:
            diff_all = abs(round(rep_05["auc"], 3) - old_m["all_attacks"])
            max_auc_diff_vs_old = max(max_auc_diff_vs_old, diff_all)
            if diff_all > 0.0011:
                parity_diffs.append({"model": mid, "metric": "all_attacks_auc", "old": old_m["all_attacks"], "new": round(rep_05["auc"], 4)})

    cd_arms: dict[str, Any] = {}
    attack_species = ("print_a4", "print_cutout", "replay_screen", "mask_3d_mannequin")
    for arm in ("fsl_best", "erm_best", "fsl_final", "erm_final", "fslk4_best", "fslk4_final"):
        entries = [v for v in cd_per_model.values() if v["arm"] == arm]
        entries.sort(key=lambda r: r["seed"])
        cd_arms[arm] = {
            "n_seeds": len(entries),
            "seeds": [e["seed"] for e in entries],
            "auc_pooled": _ms([e["at_0.5"]["auc"] for e in entries]),
            "per_attack_auc": {
                sp: _ms([e["at_0.5"]["per_attack_auc"][sp] for e in entries]) for sp in attack_species
            },
            "at_0.5": {
                "hter": _ms([e["at_0.5"]["hter"] for e in entries]),
                "bpcer": _ms([e["at_0.5"]["iso_30107_3"]["bpcer"] for e in entries]),
                "pooled_apcer": _ms([e["at_0.5"]["iso_30107_3"]["pooled_apcer"] for e in entries]),
                "worst_apcer": _ms([e["at_0.5"]["iso_30107_3"]["worst_case_apcer"] for e in entries]),
                "iso_acer": _ms([e["at_0.5"]["iso_30107_3"]["iso_acer"] for e in entries]),
                "per_attack_apcer": {
                    sp: _ms([e["at_0.5"]["iso_30107_3"]["per_attack_apcer"][sp] for e in entries]) for sp in attack_species
                },
            },
            "at_nuaa_train_eer": {
                "threshold": _ms([e["train_eer_threshold"] for e in entries]),
                "hter": _ms([e["at_nuaa_train_eer"]["hter"] for e in entries]),
                "bpcer": _ms([e["at_nuaa_train_eer"]["iso_30107_3"]["bpcer"] for e in entries]),
                "pooled_apcer": _ms([e["at_nuaa_train_eer"]["iso_30107_3"]["pooled_apcer"] for e in entries]),
                "worst_apcer": _ms([e["at_nuaa_train_eer"]["iso_30107_3"]["worst_case_apcer"] for e in entries]),
                "iso_acer": _ms([e["at_nuaa_train_eer"]["iso_30107_3"]["iso_acer"] for e in entries]),
                "tar_at_far5": _ms([e["at_nuaa_train_eer"]["tpr_at_fpr_5pct"] for e in entries]),
                "tar_at_far1": _ms([e["at_nuaa_train_eer"]["tpr_at_fpr_1pct"] for e in entries]),
                "bpcer20": _ms([e["at_nuaa_train_eer"]["bpcer_at_apcer_5pct"] for e in entries]),
                "bpcer100": _ms([e["at_nuaa_train_eer"]["bpcer_at_apcer_1pct"] for e in entries]),
                "per_attack_apcer": {
                    sp: _ms([e["at_nuaa_train_eer"]["iso_30107_3"]["per_attack_apcer"][sp] for e in entries]) for sp in attack_species
                },
            },
        }

    cd_paired: dict[str, Any] = {}
    for kind in ("best", "final"):
        seeds_6 = [2022, 2025, 2026, 2027, 2028, 2029]
        f_rows = [cd_scores_by_arm[f"fsl_{kind}"][s] for s in seeds_6]
        e_rows = [cd_scores_by_arm[f"erm_{kind}"][s] for s in seeds_6]
        cd_paired[f"fsl_{kind}_minus_erm_{kind}_pooled"] = paired_cluster_bootstrap_ci(
            cd_y, f_rows, e_rows, n_boot=2000, seed=0, score_is_spoof=True
        )
        for sp in attack_species:
            idxs = [i for i, (y, t) in enumerate(zip(cd_y, cd_types)) if y == 0 or t == sp]
            sub_y = [cd_y[i] for i in idxs]
            sub_f = [[row[i] for i in idxs] for row in f_rows]
            sub_e = [[row[i] for i in idxs] for row in e_rows]
            cd_paired[f"fsl_{kind}_minus_erm_{kind}_{sp}"] = paired_cluster_bootstrap_ci(
                sub_y, sub_f, sub_e, n_boot=2000, seed=0, score_is_spoof=True
            )

    # Media-format confound audit on Unidata/Axon (live selfie .jpg vs live video .mp4, and same-source .mp4-only)
    live_img_idx = [i for i, r in enumerate(cd_items) if r["type"] == "live" and r["file"].lower().endswith((".jpg", ".jpeg", ".png"))]
    live_vid_idx = [i for i, r in enumerate(cd_items) if r["type"] == "live" and r["file"].lower().endswith((".mp4", ".mov", ".3gp"))]
    same_src_vid_idx = [
        i for i, r in enumerate(cd_items)
        if r["source"] == "unidata_antispoofing" and r["file"].lower().endswith((".mp4", ".mov", ".3gp"))
    ]
    confound_audit: dict[str, Any] = {
        "n_live_image": len(live_img_idx),
        "n_live_video": len(live_vid_idx),
        "n_unidata_antispoofing_mp4_only": len(same_src_vid_idx),
        "arms": {},
    }
    for arm in ("fsl_best", "erm_best", "fsl_final", "erm_final"):
        seeds_6 = [2022, 2025, 2026, 2027, 2028, 2029]
        img_means = [float(np.mean([cd_scores_by_arm[arm][s][i] for i in live_img_idx])) for s in seeds_6]
        vid_means = [float(np.mean([cd_scores_by_arm[arm][s][i] for i in live_vid_idx])) for s in seeds_6]
        mp4_aucs = []
        sub_y = [0 if cd_items[i]["type"] == "live" else 1 for i in same_src_vid_idx]
        for s in seeds_6:
            sub_s = [cd_scores_by_arm[arm][s][i] for i in same_src_vid_idx]
            mp4_aucs.append(
                evaluate_predictions(sub_y, sub_s, threshold=0.5, score_is_spoof=True, include_optimistic_test_eer=False)["auc"]
            )
        confound_audit["arms"][arm] = {
            "live_img_mean_score": _ms(img_means),
            "live_vid_mean_score": _ms(vid_means),
            "vid_gt_img_seeds": int(sum(1 for a, b in zip(vid_means, img_means) if a > b)),
            "same_source_mp4_only_auc": _ms(mp4_aucs),
        }

    # Explicit parity summary against committed RESULTS.md
    old_fsl_best = old_boot["arms"]["fsl_best"]["all_attacks"]["mean"]
    old_erm_best = old_boot["arms"]["erm_best"]["all_attacks"]["mean"]
    parity_summary = {
        "status": "MATCH" if (max_auc_diff_vs_old <= 0.0011 and demo_parity["diff_auc"] < 1e-5) else "DIFF_FOUND",
        "max_per_model_auc_diff_vs_bootstrap_ci_json": round(max_auc_diff_vs_old, 6),
        "fsl_best_pooled_auc_old": round(old_fsl_best, 4),
        "fsl_best_pooled_auc_new": cd_arms["fsl_best"]["auc_pooled"]["mean"],
        "erm_best_pooled_auc_old": round(old_erm_best, 4),
        "erm_best_pooled_auc_new": cd_arms["erm_best"]["auc_pooled"]["mean"],
        "demo_check_parity": demo_parity,
        "anomalies": parity_diffs,
    }

    cd_out = {
        "n_items": len(cd_items),
        "n_live": int(sum(1 for y in cd_y if y == 0)),
        "n_spoof": int(sum(1 for y in cd_y if y == 1)),
        "parity_vs_committed_results": parity_summary,
        "format_confound_audit": confound_audit,
        "arms_summary": cd_arms,
        "paired_bootstrap": cd_paired,
        "per_model": cd_per_model,
    }
    (args.out_dir / "crossdata_30ckpt_metrics.json").write_text(
        json.dumps(cd_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out_dir / "parity_check.json").write_text(
        json.dumps(parity_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\n[N2] DONE in {elapsed:.1f}s | parity_status={parity_summary['status']}", flush=True)
    print(f"  Unidata/Axon fsl_best AUC = {cd_arms['fsl_best']['auc_pooled']['mean']:.4f} (old {old_fsl_best:.4f})", flush=True)
    print(f"  Unidata/Axon erm_best AUC = {cd_arms['erm_best']['auc_pooled']['mean']:.4f} (old {old_erm_best:.4f})", flush=True)
    print(f"  NUAA test fsl_best AUC    = {nuaa_arms['fsl_best']['test_auc']['mean']:.4f} +/- {nuaa_arms['fsl_best']['test_auc']['sd']:.4f} (unseen {nuaa_arms['fsl_best']['unseen_auc']['mean']:.4f})", flush=True)
    print(f"  NUAA test erm_best AUC    = {nuaa_arms['erm_best']['test_auc']['mean']:.4f} +/- {nuaa_arms['erm_best']['test_auc']['sd']:.4f} (unseen {nuaa_arms['erm_best']['unseen_auc']['mean']:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
