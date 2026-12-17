"""Unified training & evaluation pipeline on SynthASpoof (70/15/15 ID-disjoint + real cross-dataset).

Supports apples-to-apples comparison under one identical, leak-free protocol:
  - `erm`: Plain ResNet-18 binary classifier (fair baseline, same optimizer & transforms).
  - `fsl_official`: Official patched VISION-SJTU/UniDefense FSL (commit 6213c4e).
  - `fsl_core`, `fsl_core_pruned`, `fsl_ablation_base`, `fsl_improved`, `fsl_no_dfm`,
    `fsl_no_sim`, `fsl_v2_sim`, `fsl_v5_spec8`: Standalone self-implemented models in
    `seminar2/models/fsl_core.py`.

Protocol guarantees (ISO/IEC 19795-1 & ISO/IEC 30107-3):
  1. Strict 70/15/15 identity-disjoint train/dev/test split (fixed `--split-seed 2022`).
  2. Optional `--require-boxes` + `--expected-box-keys` guards against silently training
     on uncropped images or truncated MTCNN box caches.
  3. Operating thresholds selected strictly on held-out `dev`; primary reported metrics
     evaluated on held-out `test` (and zero-shot cross-dataset real faces) at BOTH the
     `final` step (primary, immune to dev saturation) and `best_dev` checkpoint.
  4. Saves per-image scores (`predictions.json.gz`) for two-level seed+image bootstrap
     and writes `results.json` BEFORE cross-dataset evaluation so downstream errors
     never discard a completed training run.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

# Lane-local copy of seminar2/train_synthaspoof.py with the --pseudo-domain-triplet flag (Kiet's lane,
# TASKS.md v2: shared files stay untouched). Everything else is identical to the shared script.
REPO_ROOT = Path(__file__).resolve().parents[5]
LANE_DIR = Path(__file__).resolve().parent
if str(LANE_DIR) not in sys.path:
    sys.path.insert(0, str(LANE_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seminar2.data.synthaspoof import (
    SampleRecord,
    SynthASpoofZipDataset,
    crop_face_square,
    find_synthaspoof_zip,
    index_synthaspoof_zip,
    load_face_boxes,
    split_train_dev_test_by_identity,
)
from seminar2.eval.metrics import (
    evaluate_predictions,
    measure_model_cost,
    select_dev_threshold,
)
from seminar2.eval.plots import compute_roc_det_curves, plot_det_curves, plot_roc_curves
from seminar2.models.fsl_core import SoftMarginTripletLoss, build_fsl_model
from seminar2.models.fsl_variants import VARIANT_REGISTRY, build_fsl_variant


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(image_size: int = 256):
    """Build train & eval transforms matching Cao & Ma (WACV 2025) data_m.yml."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    try:
        rrc = A.RandomResizedCrop(
            size=(image_size, image_size), scale=(0.2, 1.0), interpolation=cv2.INTER_CUBIC, p=1.0
        )
    except TypeError:
        rrc = A.RandomResizedCrop(
            height=image_size, width=image_size, scale=(0.2, 1.0), interpolation=cv2.INTER_CUBIC, p=1.0
        )

    train_tf = A.Compose(
        [
            rrc,
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ToTensorV2(),
        ]
    )
    eval_tf = A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ToTensorV2(),
        ]
    )
    return (lambda img: train_tf(image=img)["image"]), (lambda img: eval_tf(image=img)["image"])


def _stratified_subsample(records: Sequence[SampleRecord], cap: int | None, seed: int) -> list[SampleRecord]:
    if not cap or len(records) <= cap:
        return list(records)
    rng = random.Random(seed)
    by_sp: dict[str, list[SampleRecord]] = {}
    for r in records:
        by_sp.setdefault(r.species, []).append(r)
    picked: list[SampleRecord] = []
    per_sp = max(1, cap // len(by_sp))
    for sp in sorted(by_sp):
        pool = list(by_sp[sp])
        rng.shuffle(pool)
        picked.extend(pool[:per_sp])
    return picked


class SpeciesBalancedBatchSampler:
    """Yields fixed-size batches ordered [half real..., half spoof balanced across species...]."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        batch_size: int,
        num_steps: int,
        seed: int = 2022,
    ) -> None:
        if batch_size % 2 != 0:
            raise ValueError(f"batch_size must be even, got {batch_size}")
        self.batch_size = int(batch_size)
        self.half = self.batch_size // 2
        self.num_steps = int(num_steps)
        self.seed = int(seed)

        self.live_idx = [i for i, r in enumerate(records) if r.label == 0]
        by_sp: dict[str, list[int]] = {}
        for i, r in enumerate(records):
            if r.label == 1:
                by_sp.setdefault(r.species, []).append(i)
        self.spoof_species = sorted(by_sp)
        self.spoof_by_sp = by_sp
        if not self.live_idx or not self.spoof_species:
            raise ValueError("Training split requires both bona fide and spoof samples")

    def __len__(self) -> int:
        return self.num_steps

    def __iter__(self):
        rng = random.Random(self.seed)
        n_sp = len(self.spoof_species)
        base_k, rem = divmod(self.half, n_sp)
        for step in range(self.num_steps):
            reals = rng.choices(self.live_idx, k=self.half)
            fakes: list[int] = []
            rot = step % n_sp
            for j in range(n_sp):
                sp = self.spoof_species[(j + rot) % n_sp]
                k = base_k + (1 if j < rem else 0)
                if k > 0:
                    fakes.extend(rng.choices(self.spoof_by_sp[sp], k=k))
            yield reals + fakes


def build_model_and_losses(
    model_name: str,
    *,
    pretrained_path: Path | None = None,
    unidefense_repo: Path | None = None,
    lambda_lf: float = 1.0,
    lambda_triplet: float = 0.1,
    disable_dfm: bool = False,
    disable_sim: bool = False,
    pseudo_domain_triplet: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    meta: dict[str, Any] = {
        "model_name": model_name,
        "lambda_lf": lambda_lf,
        "lambda_triplet": lambda_triplet,
        "disable_dfm": disable_dfm,
        "disable_sim": disable_sim,
        "pseudo_domain_triplet": pseudo_domain_triplet,
    }
    if (disable_dfm or disable_sim) and model_name != "fsl_official":
        raise ValueError("--disable-dfm / --disable-sim apply to fsl_official only (official-code ablation)")
    if pseudo_domain_triplet and model_name != "fsl_official":
        raise ValueError("--pseudo-domain-triplet applies to fsl_official only (seminar2/lanes/kiet/bonus/pseudo_domain/pseudo_domain.py)")
    if model_name == "erm":
        net = torchvision.models.resnet18(weights=None)
        if pretrained_path is not None and pretrained_path.exists():
            state = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            net.load_state_dict(state, strict=False)
        net.fc = nn.Linear(512, 2)
        meta["kind"] = "erm"
        return net, meta

    if model_name == "fsl_official":
        if unidefense_repo is None or not unidefense_repo.exists():
            raise FileNotFoundError(f"UniDefense repo required for fsl_official, got {unidefense_repo}")
        sys.path.insert(0, str(unidefense_repo))
        from loss.triplet_loss import OriginalTripletLoss  # type: ignore
        from model.fsl import FSL  # type: ignore

        pre_str = str(pretrained_path) if (pretrained_path and pretrained_path.exists()) else None
        net = FSL(
            num_classes=2,
            mid_depth=256,
            drop_rate=0.5,
            freq_norm="ortho",
            patch_size=16,
            mc_steps=3,
            pretrained=pre_str,
            disable_dfm=disable_dfm,
            disable_sim=disable_sim,
        )
        # FSL(**kwargs) silently swallows unknown keywords: fail loudly if the ablation patch is missing
        if (disable_dfm or disable_sim) and (
            getattr(net, "disable_dfm", None) != disable_dfm or getattr(net, "disable_sim", None) != disable_sim
        ):
            raise RuntimeError(
                "UniDefense FSL lacks the ablation switches: run seminar2/lanes/kiet/patches/ablation_switches.py on "
                f"{unidefense_repo} first"
            )
        meta["kind"] = "fsl_official"
        meta["triplet_fn"] = OriginalTripletLoss()
        if pseudo_domain_triplet:
            from pseudo_domain import PseudoDomainTripletLoss  # lazy: default runs never import it

            # proposal: replaces FSL's binary soft-margin triplet by the pseudo-domain asymmetric one
            meta["fsl_triplet_fn"] = meta["triplet_fn"]  # kept for a no-grad reference value in the log
            meta["triplet_fn"] = PseudoDomainTripletLoss()
        return net, meta

    if model_name in VARIANT_REGISTRY:
        net = build_fsl_variant(model_name, pretrained_path=pretrained_path)
    else:
        net = build_fsl_model(model_name, pretrained_path=pretrained_path)
    meta["kind"] = "fsl_core"
    meta["triplet_fn"] = SoftMarginTripletLoss(mode=net.cfg.triplet_mode)
    meta["use_sam"] = bool(getattr(net, "prefers_sam", False))
    meta["sam_rho"] = float(getattr(net, "sam_rho", 0.05))
    return net, meta


def fsl_official_loss(
    out: dict[str, Any],
    batch_labels: torch.Tensor,
    half: int,
    *,
    triplet_fn: nn.Module,
    ce_loss_fn: nn.Module,
    lambda_lf: float,
    lambda_triplet: float,
    triplet_targets: torch.Tensor | None = None,
):
    """Loss of `--model fsl_official` (mirrors engine/abstract_engine.py::train_fsl_model).

    `triplet_targets` is None by default, so the triplet sees the binary labels exactly as before
    the pseudo-domain flag existed; with `--pseudo-domain-triplet` it receives the domain ids.
    """
    device = batch_labels.device
    ld_ = out.get("loss_dict", {})
    tri_t = batch_labels if triplet_targets is None else triplet_targets
    l_ce = ce_loss_fn(out["cls_out"], batch_labels)
    l_lf = (ld_["freq"][:half].mean() + ld_["freq"][half:].mean()) if ld_.get("freq") is not None else torch.tensor(0.0, device=device)
    l_tri = sum(triplet_fn(f, tri_t) for f in ld_["triplet"]) if ld_.get("triplet") is not None else torch.tensor(0.0, device=device)
    l_aux = torch.tensor(0.0, device=device)
    return l_ce + lambda_lf * l_lf + lambda_triplet * l_tri, l_ce, l_lf, l_tri, l_aux


def forward_logits(model: nn.Module, x: torch.Tensor, kind: str) -> torch.Tensor:
    out = model(x)
    return out if kind == "erm" else out["cls_out"]


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    kind: str,
) -> tuple[list[int], list[float], list[str], list[str]]:
    was_training = model.training
    model.eval()
    ys: list[int] = []
    scores: list[float] = []
    species: list[str] = []
    ids: list[str] = []
    for imgs, labels, sps, idents in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = forward_logits(model, imgs, kind)
        prob_spoof = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
        ys.extend(int(v) for v in labels.tolist())
        scores.extend(float(v) for v in prob_spoof)
        species.extend(str(s) for s in sps)
        ids.extend(str(i) for i in idents)
    if was_training:
        model.train()
    return ys, scores, species, ids


def _collect_unidata_axon_items(input_root: Path) -> list[tuple[str, str, str, str]]:
    def find_root(slug: str) -> str | None:
        c = [p for p in glob.glob(str(input_root / "**" / ""), recursive=True) if p.rstrip("/\\").endswith(slug)]
        return c[0] if c else None

    out: list[tuple[str, str, str, str]] = []
    seen_live: set[str] = set()
    r = find_root("anti-spoofing")
    if r:
        for f in glob.glob(os.path.join(r, "**", "*.*"), recursive=True):
            low = f.replace("\\", "/").lower()
            sid = os.path.basename(f).split("__")[0].split(".")[0]
            if "/live_selfie/" in low:
                out.append((f, "live", "unidata_antispoofing", sid + "_selfie"))
            elif "/live_video/" in low:
                out.append((f, "live", "unidata_antispoofing", sid + "_video"))
            elif "/cut-out printouts/" in low:
                out.append((f, "print_cutout", "unidata_antispoofing", sid))
            elif "/printouts/" in low:
                out.append((f, "print_a4", "unidata_antispoofing", sid))
            elif "/replay/" in low:
                out.append((f, "replay_screen", "unidata_antispoofing", sid))
        seen_live = {x[3] for x in out if x[1] == "live"}

    r = find_root("anti-spoofing-live")
    if r:
        for f in glob.glob(os.path.join(r, "samples", "*", "*.*")):
            sid = os.path.basename(os.path.dirname(f))
            kind = "_selfie" if "selfie" in f.lower() else "_video"
            if sid + kind not in seen_live:
                out.append((f, "live", "unidata_live", sid + kind))

    r = find_root("monitors-replay-attacks-dataset")
    if r:
        for f in glob.glob(os.path.join(r, "attacks", "*.*")):
            out.append((f, "replay_screen", "unidata_monitors", os.path.basename(f)))

    r = find_root("liveness-detection-real-and-display-attacks-5k")
    if r:
        for f in glob.glob(os.path.join(r, "**", "Real", "*.*"), recursive=True):
            out.append((f, "live", "axon_replay", os.path.basename(f)))
        for f in glob.glob(os.path.join(r, "**", "Screen", "*.*"), recursive=True):
            out.append((f, "replay_screen", "axon_replay", os.path.basename(f)))

    r = find_root("3d-mannequin-dataset-for-liveness-detection")
    if r:
        for f in glob.glob(os.path.join(r, "**", "*.jpg"), recursive=True):
            out.append((f, "mask_3d_mannequin", "axon_mannequin", os.path.basename(f)))

    valid_ext = {"jpg", "jpeg", "png", "mp4", "mov", "3gp"}
    return [x for x in out if x[0].lower().rsplit(".", 1)[-1] in valid_ext]


@torch.no_grad()
def evaluate_crossdata_unidata_axon(
    models_by_tag: dict[str, tuple[nn.Module, float]],
    kind: str,
    device: torch.device,
    input_root: Path,
    eval_tf,
    *,
    frames_per_video: int = 8,
    crop_scale: float = 1.3,
    min_prob: float = 0.9,
    limit: int | None = None,
) -> dict[str, Any] | None:
    """Evaluate one or more checkpoints zero-shot on public Unidata & Axon real faces.

    Runs MTCNN face cropping ONCE per sample and scores all checkpoints (e.g. `final`
    and `best_dev`) on the exact same cropped faces.
    """
    items = _collect_unidata_axon_items(input_root)
    if not items:
        return None
    if limit is not None:
        # Ensure both live and spoof are sampled during small smoke tests
        lives = [x for x in items if x[1] == "live"]
        spoofs = [x for x in items if x[1] != "live"]
        half = max(1, limit // 2)
        items = lives[:half] + spoofs[: max(1, limit - half)]

    from facenet_pytorch import MTCNN

    mtcnn = MTCNN(keep_all=True, device=device)
    for m, _ in models_by_tag.values():
        m.eval()

    def read_frames(path: str) -> list[np.ndarray]:
        ext = path.lower().rsplit(".", 1)[-1]
        if ext in ("jpg", "jpeg", "png"):
            im = cv2.imread(path)
            return [im] if im is not None else []
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        frames_out: list[np.ndarray] = []
        for idx in np.linspace(0, n - 1, frames_per_video).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok:
                frames_out.append(fr)
        cap.release()
        return frames_out

    def detect_crop(bgr: np.ndarray) -> np.ndarray | None:
        for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
            im = bgr if rot is None else cv2.rotate(bgr, rot)
            h, w = im.shape[:2]
            scale = 960.0 / max(h, w)
            small = cv2.resize(im, (int(w * scale), int(h * scale))) if scale < 1.0 else im
            rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            boxes, probs = mtcnn.detect(rgb_small)
            if boxes is not None and probs is not None:
                valid = [
                    b
                    for b, p in zip(boxes, probs)
                    if p is not None and float(p) >= min_prob
                ]
                if valid:
                    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in valid]
                    best = valid[int(np.argmax(areas))] / (scale if scale < 1.0 else 1.0)
                    rgb_full = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                    return crop_face_square(rgb_full, best, scale=crop_scale)
        return None

    rows: list[dict[str, Any]] = []
    no_face_items: list[str] = []
    for path, typ, src, sid in items:
        faces = [c for c in (detect_crop(fr) for fr in read_frames(path)) if c is not None]
        if not faces:
            no_face_items.append(os.path.basename(path))
            continue
        batch = torch.stack([eval_tf(face) for face in faces], dim=0).to(device)
        sc_map: dict[str, float] = {}
        for tag, (net, _thr) in models_by_tag.items():
            probs = torch.softmax(forward_logits(net, batch, kind), dim=1)[:, 1].cpu().tolist()
            sc_map[tag] = float(np.mean(probs))
        rows.append(
            {
                "file": os.path.basename(path),
                "type": typ,
                "source": src,
                "id": sid,
                "n_faces": len(faces),
                "scores": sc_map,
            }
        )

    y_true = [0 if r["type"] == "live" else 1 for r in rows]
    atypes = [r["type"] for r in rows]
    reports: dict[str, Any] = {}
    if len(set(y_true)) == 2:
        for tag, (_net, dev_thr) in models_by_tag.items():
            sc = [r["scores"][tag] for r in rows]
            reports[tag] = {
                "at_dev_threshold": evaluate_predictions(
                    y_true,
                    sc,
                    threshold=dev_thr,
                    threshold_source=f"synthaspoof_dev_eer_{tag}",
                    attack_types=atypes,
                    score_is_spoof=True,
                    include_optimistic_test_eer=True,
                ),
                "at_fixed_05": evaluate_predictions(
                    y_true,
                    sc,
                    threshold=0.5,
                    threshold_source="fixed_0.5",
                    attack_types=atypes,
                    score_is_spoof=True,
                    include_optimistic_test_eer=False,
                ),
            }

    return {
        "n_discovered": len(items),
        "n_evaluated": len(rows),
        "n_no_face": len(no_face_items),
        "fta_pct": round(100.0 * len(no_face_items) / max(1, len(items)), 3),
        "min_prob": float(min_prob),
        "reports": reports,
        "items": rows,
    }


@torch.no_grad()
def evaluate_crossdata_nuaa(
    models_by_tag: dict[str, tuple[nn.Module, float]],
    kind: str,
    device: torch.device,
    nuaa_dir: Path,
    eval_tf,
    *,
    mtcnn_crop: bool = False,
    crop_scale: float = 1.3,
    min_prob: float = 0.9,
) -> dict[str, Any] | None:
    """Evaluate checkpoints zero-shot on NUAA test lists (`client_test_face.txt` / `imposter_test_face.txt`).

    Note: Official NUAA `Detectedface` images are already pre-cropped by NUAA's detector
    (different crop margin than MTCNN 1.3x). Set `mtcnn_crop=True` only on raw NUAA images.
    """
    c_list = nuaa_dir / "client_test_face.txt"
    i_list = nuaa_dir / "imposter_test_face.txt"
    if not c_list.exists() or not i_list.exists():
        return None

    samples: list[tuple[Path, int, str]] = []
    for txt_path, lbl, sub in (
        (c_list, 0, "ClientFace"),
        (i_list, 1, "ImposterFace"),
    ):
        for line in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            rel = line.strip().split()[0].replace("\\", "/") if line.strip() else ""
            if not rel:
                continue
            cand = nuaa_dir / sub / rel
            if not cand.exists():
                cand = nuaa_dir / rel
            if cand.exists():
                samples.append((cand, lbl, "live" if lbl == 0 else "print_nuaa"))

    if not samples:
        return None

    mtcnn = None
    if mtcnn_crop:
        from facenet_pytorch import MTCNN

        mtcnn = MTCNN(keep_all=True, device=device)

    for m, _ in models_by_tag.values():
        m.eval()

    rows: list[dict[str, Any]] = []
    no_face = 0
    for p, lbl, typ in samples:
        bgr = cv2.imread(str(p))
        if bgr is None:
            no_face += 1
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if mtcnn is not None:
            boxes, probs = mtcnn.detect(rgb)
            valid = (
                [b for b, pr in zip(boxes, probs) if pr is not None and float(pr) >= min_prob]
                if (boxes is not None and probs is not None)
                else []
            )
            if not valid:
                no_face += 1
                continue
            best = max(valid, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            rgb = crop_face_square(rgb, best, scale=crop_scale)
        x = eval_tf(rgb).unsqueeze(0).to(device)
        sc_map = {
            tag: float(torch.softmax(forward_logits(net, x, kind), dim=1)[0, 1].item())
            for tag, (net, _thr) in models_by_tag.items()
        }
        rows.append({"file": p.name, "label": lbl, "type": typ, "scores": sc_map})

    y_true = [r["label"] for r in rows]
    atypes = [r["type"] for r in rows]
    reports: dict[str, Any] = {}
    if len(set(y_true)) == 2:
        for tag, (_net, dev_thr) in models_by_tag.items():
            sc = [r["scores"][tag] for r in rows]
            reports[tag] = {
                "at_dev_threshold": evaluate_predictions(
                    y_true,
                    sc,
                    threshold=dev_thr,
                    threshold_source=f"synthaspoof_dev_eer_{tag}",
                    attack_types=atypes,
                    score_is_spoof=True,
                    include_optimistic_test_eer=True,
                ),
                "at_fixed_05": evaluate_predictions(
                    y_true,
                    sc,
                    threshold=0.5,
                    threshold_source="fixed_0.5",
                    attack_types=atypes,
                    score_is_spoof=True,
                    include_optimistic_test_eer=False,
                ),
            }

    return {
        "preprocessing": f"mtcnn_{crop_scale}x" if mtcnn_crop else "nuaa_detectedface_precropped",
        "n_discovered": len(samples),
        "n_evaluated": len(rows),
        "n_no_face": no_face,
        "fta_pct": round(100.0 * no_face / max(1, len(samples)), 3),
        "reports": reports,
        "items": rows,
    }


def train_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    zip_path = Path(args.zip) if args.zip else find_synthaspoof_zip()
    records, _zip_meta = index_synthaspoof_zip(zip_path)

    # Strict 70/15/15 identity-disjoint split (dev = model/threshold selection; test = held-out reporting)
    train_all, dev_all, test_all = split_train_dev_test_by_identity(
        records,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        test_ratio=args.test_ratio,
        seed=args.split_seed,
    )

    # Strict MTCNN box validation (prevents silently training on uncropped images or truncated caches)
    face_boxes: dict[str, list[float] | None] | None = None
    if args.boxes:
        bp = Path(args.boxes)
        if not bp.exists():
            raise FileNotFoundError(f"MTCNN boxes file not found: {bp}")
        face_boxes = load_face_boxes(bp)
        if args.expected_box_keys and len(face_boxes) != args.expected_box_keys:
            raise ValueError(
                f"MTCNN box cache key count mismatch: got {len(face_boxes)}, expected {args.expected_box_keys}"
            )
    elif args.require_boxes:
        raise ValueError("--require-boxes is set, but --boxes was not provided")

    fta_info: dict[str, Any] = {
        "boxes_used": face_boxes is not None,
        "box_key_count": len(face_boxes) if face_boxes is not None else 0,
        "crop_scale": args.crop_scale,
        "min_prob": args.mtcnn_min_prob,
    }
    if face_boxes is not None:
        for name, split_recs in (("train", train_all), ("dev", dev_all), ("test", test_all)):
            miss = sum(1 for r in split_recs if face_boxes.get(r.member) is None)
            fta_info[f"{name}_no_face"] = miss
            fta_info[f"{name}_fta_pct"] = round(100.0 * miss / max(1, len(split_recs)), 3)

    dev_recs = _stratified_subsample(dev_all, args.max_dev_samples, seed=args.split_seed)
    test_recs = _stratified_subsample(test_all, args.max_test_samples, seed=args.split_seed + 1)

    train_tf, eval_tf = build_transforms(image_size=args.image_size)
    train_ds = SynthASpoofZipDataset(
        zip_path,
        train_all,
        image_size=args.image_size,
        transform=train_tf,
        return_metadata=False,
        face_boxes=face_boxes,
        crop_scale=args.crop_scale,
        drop_missing_faces=True,
    )
    dev_ds = SynthASpoofZipDataset(
        zip_path,
        dev_recs,
        image_size=args.image_size,
        transform=eval_tf,
        return_metadata=True,
        face_boxes=face_boxes,
        crop_scale=args.crop_scale,
        drop_missing_faces=True,
    )
    test_ds = SynthASpoofZipDataset(
        zip_path,
        test_recs,
        image_size=args.image_size,
        transform=eval_tf,
        return_metadata=True,
        face_boxes=face_boxes,
        crop_scale=args.crop_scale,
        drop_missing_faces=True,
    )

    batch_sampler = SpeciesBalancedBatchSampler(
        train_ds.records, batch_size=args.batch_size, num_steps=args.steps, seed=args.seed
    )
    use_pd = bool(getattr(args, "pseudo_domain_triplet", False))
    if use_pd and args.model != "fsl_official":
        raise ValueError("--pseudo-domain-triplet applies to fsl_official only")
    # same indices and same sampler; the wrapper only adds the record's pseudo-domain id to each item
    if use_pd:
        from pseudo_domain import DomainLabeledDataset, domain_counts  # lazy, as above

        train_loader_ds = DomainLabeledDataset(train_ds)
    else:
        train_loader_ds = train_ds
    train_loader = DataLoader(
        train_loader_ds,
        batch_sampler=batch_sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model, meta = build_model_and_losses(
        args.model,
        pretrained_path=Path(args.pretrained) if args.pretrained else None,
        unidefense_repo=Path(args.unidefense_repo) if args.unidefense_repo else None,
        lambda_lf=args.lambda_lf,
        lambda_triplet=args.lambda_triplet,
        disable_dfm=args.disable_dfm,
        disable_sim=args.disable_sim,
        pseudo_domain_triplet=use_pd,
    )
    kind = meta["kind"]
    pd_stats: dict[str, Any] | None = None
    if use_pd:
        pd_map = train_loader_ds.domain_map
        pd_stats = {
            "domain_map": pd_map,
            "n_domains": len(pd_map),
            "steps_with_all_domains": 0,
            "min_count_any_domain": None,
            "loss_finite_steps": 0,
            "first_counts": None,
        }
    model = model.to(device)

    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.999),
        amsgrad=True,
    )
    ce_loss_fn = nn.CrossEntropyLoss()

    history: list[dict[str, Any]] = []
    best_score = -1e9
    best_step = 0
    best_dev_thr = 0.5
    best_ckpt_path = out_dir / f"{args.model}_best_s{args.seed}.pt"
    final_ckpt_path = out_dir / f"{args.model}_final_s{args.seed}.pt"

    half = args.batch_size // 2
    def _forward_and_loss(batch_imgs: torch.Tensor, batch_labels: torch.Tensor, batch_domains: torch.Tensor | None = None):
        if kind == "erm":
            logits_ = model(batch_imgs)
            l_ce = ce_loss_fn(logits_, batch_labels)
            l_lf = torch.tensor(0.0, device=device)
            l_tri = torch.tensor(0.0, device=device)
            l_aux = torch.tensor(0.0, device=device)
            return l_ce, l_ce, l_lf, l_tri, l_aux
        if kind == "fsl_official":
            out_ = model(batch_imgs, sum_real=half, sum_fake=half)
            if use_pd:
                with torch.no_grad():  # reference value of FSL's own triplet on the same features (log only)
                    ld_ref = out_.get("loss_dict", {})
                    pd_ref["fsl_tri"] = float(sum(meta["fsl_triplet_fn"](f.detach(), batch_labels) for f in ld_ref["triplet"])) if ld_ref.get("triplet") is not None else float("nan")
            return fsl_official_loss(
                out_,
                batch_labels,
                half,
                triplet_fn=meta["triplet_fn"],
                ce_loss_fn=ce_loss_fn,
                lambda_lf=args.lambda_lf,
                lambda_triplet=args.lambda_triplet,
                triplet_targets=batch_domains,
            )
        out_ = model(batch_imgs, targets=batch_labels)
        ld_ = out_["loss_dict"]
        l_ce = ce_loss_fn(out_["cls_out"], batch_labels)
        l_lf = (ld_["freq"][:half].mean() + ld_["freq"][half:].mean()) if ld_.get("freq") is not None else torch.tensor(0.0, device=device)
        l_tri = meta["triplet_fn"](ld_["triplet_feat"], batch_labels) if ld_.get("triplet_feat") is not None else torch.tensor(0.0, device=device)
        l_aux = ld_["aux"] if ld_.get("aux") is not None else torch.tensor(0.0, device=device)
        return l_ce + args.lambda_lf * l_lf + args.lambda_triplet * l_tri + l_aux, l_ce, l_lf, l_tri, l_aux

    use_sam = bool(meta.get("use_sam", False))
    sam_rho = float(meta.get("sam_rho", 0.05))

    pd_ref: dict[str, float] = {}
    t_train_start = time.perf_counter()
    model.train()
    for step, batch in enumerate(train_loader, 1):
        imgs, labels = batch[0], batch[1]
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        domains = batch[2].to(device, non_blocking=True) if use_pd else None
        optimizer.zero_grad(set_to_none=True)

        total_loss, loss_ce, loss_lf, loss_tri, _loss_aux = _forward_and_loss(imgs, labels, domains)
        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {total_loss.item()}")
        if use_pd:
            pd_counts = domain_counts(batch[2], pd_stats["n_domains"])
            if min(pd_counts) > 0:
                pd_stats["steps_with_all_domains"] += 1
            m_ = min(pd_counts)
            pd_stats["min_count_any_domain"] = m_ if pd_stats["min_count_any_domain"] is None else min(m_, pd_stats["min_count_any_domain"])
            if pd_stats["first_counts"] is None:
                pd_stats["first_counts"] = pd_counts
            if torch.isfinite(loss_tri):
                pd_stats["loss_finite_steps"] += 1
        total_loss.backward()

        if use_sam:
            # First SAM ascent step: perturb weights along gradient norm direction
            grad_norms = [p.grad.norm(p=2) for p in model.parameters() if p.grad is not None]
            if grad_norms:
                g_norm = torch.norm(torch.stack(grad_norms), p=2).clamp(min=1e-12)
                scale = sam_rho / g_norm
                eps_map: list[tuple[torch.Tensor, torch.Tensor]] = []
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            e_w = p.grad * scale
                            p.add_(e_w)
                            eps_map.append((p, e_w))
                optimizer.zero_grad(set_to_none=True)
                sam_loss, _, _, _, _ = _forward_and_loss(imgs, labels)
                if not torch.isfinite(sam_loss):
                    raise RuntimeError(f"Non-finite SAM loss at step {step}: {sam_loss.item()}")
                sam_loss.backward()
                with torch.no_grad():
                    for p, e_w in eps_map:
                        p.sub_(e_w)
        optimizer.step()

        if step == 1 or step % args.log_every == 0:
            step_s = (time.perf_counter() - t_train_start) / step
            print(
                f"[{args.model} s{args.seed}] step {step}/{args.steps} ({step_s:.3f}s/step) "
                f"total={total_loss.item():.4f} ce={loss_ce.item():.4f} "
                f"lf={loss_lf.item():.4f} tri={loss_tri.item():.4f}"
                + (f" pd_counts={pd_counts} fsl_tri_ref={pd_ref.get('fsl_tri', float('nan')):.4f}" if use_pd else ""),
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            dev_y, dev_s, dev_sp, _dev_ids = evaluate_loader(model, dev_loader, device, kind)
            sel = select_dev_threshold(dev_y, dev_s, criterion="eer", score_is_spoof=True)
            dev_rep = evaluate_predictions(
                dev_y,
                dev_s,
                threshold=sel["threshold"],
                threshold_source="dev_eer",
                attack_types=dev_sp,
                score_is_spoof=True,
                include_optimistic_test_eer=False,
            )
            criterion_val = dev_rep["auc"] - dev_rep["hter"]
            row = {
                "step": step,
                "train_total_loss": round(float(total_loss.item()), 5),
                "dev_auc": round(dev_rep["auc"], 5),
                "dev_hter": round(dev_rep["hter"], 5),
                "dev_eer_threshold": round(sel["threshold"], 6),
                "dev_tar_far5": round(dev_rep["tpr_at_fpr_5pct"], 5),
                "dev_tar_far1": round(dev_rep["tpr_at_fpr_1pct"], 5),
                "dev_worst_apcer": round(dev_rep["iso_30107_3"]["worst_case_apcer"], 5),
                "dev_worst_types": dev_rep["iso_30107_3"]["worst_attack_types"],
                "dev_iso_acer": round(dev_rep["iso_30107_3"]["iso_acer"], 5),
            }
            history.append(row)
            print(
                f"[DEV {args.model} s{args.seed}] step={step} AUC={row['dev_auc']:.4f} "
                f"HTER={row['dev_hter']*100:.2f}% thr={row['dev_eer_threshold']:.4f} "
                f"worstAPCER={row['dev_worst_apcer']*100:.2f}% ({','.join(row['dev_worst_types'])})",
                flush=True,
            )
            if criterion_val > best_score:
                best_score = criterion_val
                best_step = step
                best_dev_thr = float(sel["threshold"])
                torch.save(
                    {
                        "model_name": args.model,
                        "seed": args.seed,
                        "step": step,
                        "dev_eer_threshold": best_dev_thr,
                        "state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )

    train_seconds = round(time.perf_counter() - t_train_start, 2)
    final_dev_thr = float(history[-1]["dev_eer_threshold"])
    torch.save(
        {
            "model_name": args.model,
            "seed": args.seed,
            "step": args.steps,
            "dev_eer_threshold": final_dev_thr,
            "state_dict": model.state_dict(),
        },
        final_ckpt_path,
    )

    # Evaluate BOTH `final` (PRIMARY) and `best_dev` checkpoints on dev & held-out test
    ckpt_eval: dict[str, Any] = {}
    predictions_store: dict[str, Any] = {}
    plot_dir = out_dir / "plots"

    for tag, ckpt_path in (("final", final_ckpt_path), ("best_dev", best_ckpt_path)):
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
        dev_y, dev_s, dev_sp, dev_ids = evaluate_loader(model, dev_loader, device, kind)
        sel = select_dev_threshold(dev_y, dev_s, criterion="eer", score_is_spoof=True)
        thr = float(sel["threshold"])
        dev_rep = evaluate_predictions(
            dev_y, dev_s, threshold=thr, threshold_source=f"dev_eer_{tag}",
            attack_types=dev_sp, score_is_spoof=True, include_optimistic_test_eer=False,
        )

        test_y, test_s, test_sp, test_ids = evaluate_loader(model, test_loader, device, kind)
        test_rep = evaluate_predictions(
            test_y, test_s, threshold=thr, threshold_source=f"dev_eer_{tag}",
            attack_types=test_sp, score_is_spoof=True, include_optimistic_test_eer=True,
        )
        ckpt_eval[tag] = {
            "step": int(blob["step"]),
            "dev_eer_threshold": thr,
            "dev_report": dev_rep,
            "test_report": test_rep,
        }
        predictions_store[tag] = {
            "dev": {"y": dev_y, "scores": dev_s, "species": dev_sp, "ids": dev_ids},
            "test": {"y": test_y, "scores": test_s, "species": test_sp, "ids": test_ids},
        }
        if tag == "final":
            test_curve = compute_roc_det_curves(test_y, test_s, score_is_spoof=True)
            plot_roc_curves(
                [{"label": f"{args.model} s{args.seed} final (test)", **test_curve}],
                plot_dir / f"roc_test_{args.model}_s{args.seed}.png",
                title=f"SynthASpoof Held-Out Test ROC ({args.model}, seed {args.seed})",
            )
            plot_det_curves(
                [{"label": f"{args.model} s{args.seed} final (test)", **test_curve}],
                plot_dir / f"det_test_{args.model}_s{args.seed}.png",
                title=f"SynthASpoof Held-Out Test DET ({args.model}, seed {args.seed})",
            )

    cost = measure_model_cost(
        model, input_shape=(1, 3, args.image_size, args.image_size), warmup=3, runs=15, device=str(device)
    )

    summary: dict[str, Any] = {
        # aggregate_runs.py groups runs by "model": an ablation sets --run-tag so it is not pooled with its base model
        "model": args.run_tag or args.model,
        "base_model": args.model,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "split_ratios": [args.train_ratio, args.dev_ratio, args.test_ratio],
        "primary_checkpoint": "final",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lambda_lf": args.lambda_lf,
        "lambda_triplet": args.lambda_triplet,
        "disable_dfm": bool(args.disable_dfm),
        "disable_sim": bool(args.disable_sim),
        "pseudo_domain_triplet": use_pd,
        "pseudo_domain": pd_stats,
        "train_images": len(train_ds),
        "dev_images": len(dev_ds),
        "test_images": len(test_ds),
        "train_seconds": train_seconds,
        "sec_per_step": round(train_seconds / max(1, args.steps), 4),
        "fta": fta_info,
        "cost": cost,
        "best_dev_step": best_step,
        "checkpoints": ckpt_eval,
        "crossdata_unidata_axon": None,
        "crossdata_nuaa": None,
        "history": history,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    # Flush results.json and predictions.json.gz BEFORE cross-dataset eval so errors there never lose training
    res_path = out_dir / "results.json"
    pred_path = out_dir / "predictions.json.gz"
    res_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with gzip.open(pred_path, "wt", encoding="utf-8") as fh:
        json.dump(predictions_store, fh, separators=(",", ":"))
    print(f"Flushed pre-crossdata results to {res_path}", flush=True)

    # Build two model instances (final & best_dev) for single-pass MTCNN cross-dataset scoring
    if args.crossdata_root or args.nuaa_dir:
        m_final, _ = build_model_and_losses(
            args.model,
            unidefense_repo=Path(args.unidefense_repo) if args.unidefense_repo else None,
            disable_dfm=args.disable_dfm,
            disable_sim=args.disable_sim,
        )
        m_final.load_state_dict(torch.load(final_ckpt_path, map_location=device, weights_only=False)["state_dict"])
        m_final = m_final.to(device).eval()

        m_best, _ = build_model_and_losses(
            args.model,
            unidefense_repo=Path(args.unidefense_repo) if args.unidefense_repo else None,
            disable_dfm=args.disable_dfm,
            disable_sim=args.disable_sim,
        )
        m_best.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=False)["state_dict"])
        m_best = m_best.to(device).eval()

        models_by_tag = {
            "final": (m_final, ckpt_eval["final"]["dev_eer_threshold"]),
            "best_dev": (m_best, ckpt_eval["best_dev"]["dev_eer_threshold"]),
        }

        if args.crossdata_root:
            cd_res = evaluate_crossdata_unidata_axon(
                models_by_tag,
                kind,
                device,
                Path(args.crossdata_root),
                eval_tf,
                crop_scale=args.crop_scale,
                min_prob=args.mtcnn_min_prob,
                limit=args.crossdata_limit,
            )
            if cd_res is not None:
                predictions_store["crossdata_unidata_axon"] = cd_res["items"]
                summary["crossdata_unidata_axon"] = {k: v for k, v in cd_res.items() if k != "items"}
                rows = cd_res["items"]
                cd_y = [0 if r["type"] == "live" else 1 for r in rows]
                if len(set(cd_y)) == 2:
                    cd_s = [r["scores"]["final"] for r in rows]
                    cd_curve = compute_roc_det_curves(cd_y, cd_s, score_is_spoof=True)
                    plot_roc_curves(
                        [{"label": f"{args.model} s{args.seed} final (Unidata/Axon)", **cd_curve}],
                        plot_dir / f"roc_crossdata_{args.model}_s{args.seed}.png",
                        title=f"Cross-Dataset ROC ({args.model}, seed {args.seed})",
                    )
                    plot_det_curves(
                        [{"label": f"{args.model} s{args.seed} final (Unidata/Axon)", **cd_curve}],
                        plot_dir / f"det_crossdata_{args.model}_s{args.seed}.png",
                        title=f"Cross-Dataset DET ({args.model}, seed {args.seed})",
                    )

        if args.nuaa_dir:
            nuaa_res = evaluate_crossdata_nuaa(
                models_by_tag,
                kind,
                device,
                Path(args.nuaa_dir),
                eval_tf,
                mtcnn_crop=args.nuaa_mtcnn_crop,
                crop_scale=args.crop_scale,
                min_prob=args.mtcnn_min_prob,
            )
            if nuaa_res is not None:
                predictions_store["crossdata_nuaa"] = nuaa_res["items"]
                summary["crossdata_nuaa"] = {k: v for k, v in nuaa_res.items() if k != "items"}

        summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        res_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with gzip.open(pred_path, "wt", encoding="utf-8") as fh:
            json.dump(predictions_store, fh, separators=(",", ":"))
        print(f"Updated final results + per-image predictions at {res_path}", flush=True)

    train_ds.close()
    dev_ds.close()
    test_ds.close()
    return summary


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train and evaluate FAS models on SynthASpoof (70/15/15).")
    ap.add_argument(
        "--model",
        default="fsl_core",
        choices=[
            "erm",
            "fsl_official",
            "fsl_core",
            "fsl_core_pruned",
            "fsl_ablation_base",
            "fsl_improved",
            "fsl_k4",
            "fsl_no_dfm",
            "fsl_no_sim",
            "fsl_v1_rim",
            "fsl_v2_sim",
            "fsl_v5_spec8",
            *sorted(VARIANT_REGISTRY.keys()),
        ],
    )
    ap.add_argument("--zip", type=str, default=None, help="Path to SynthASpoof.zip")
    ap.add_argument("--boxes", type=str, default=None, help="Precomputed MTCNN boxes .json.gz")
    ap.add_argument("--require-boxes", action="store_true", help="Fail loudly if --boxes is missing")
    ap.add_argument("--expected-box-keys", type=int, default=None, help="Assert exact key count in --boxes")
    ap.add_argument("--crop-scale", type=float, default=1.3)
    ap.add_argument("--mtcnn-min-prob", type=float, default=0.9)
    ap.add_argument("--pretrained", type=str, default=None, help="Path to resnet18-5c106cde.pth")
    ap.add_argument("--unidefense-repo", type=str, default=None, help="Path to patched UniDefense repo")
    ap.add_argument("--crossdata-root", type=str, default=None, help="Root containing public Unidata/Axon datasets")
    ap.add_argument("--crossdata-limit", type=int, default=None, help="Optional cap for crossdata smoke tests")
    ap.add_argument("--nuaa-dir", type=str, default=None, help="Optional local NUAA directory for cross-dataset eval")
    ap.add_argument("--nuaa-mtcnn-crop", action="store_true", help="Run MTCNN crop on raw NUAA (off for Detectedface)")
    ap.add_argument("--out-dir", type=str, default="tmp/synthaspoof_run")
    ap.add_argument("--seed", type=int, default=2022)
    ap.add_argument("--split-seed", type=int, default=2022)
    ap.add_argument("--train-ratio", type=float, default=0.70)
    ap.add_argument("--dev-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--max-dev-samples", type=int, default=4000)
    ap.add_argument("--max-test-samples", type=int, default=None)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-5)
    ap.add_argument("--lambda-lf", type=float, default=1.0)
    ap.add_argument("--lambda-triplet", type=float, default=0.1)
    ap.add_argument("--run-tag", default=None, help="Name stored as results.json 'model' (e.g. fsl_official_nolf for an ablation)")
    ap.add_argument("--disable-dfm", action="store_true", help="fsl_official ablation: DFM never masks (needs patches/ablation_switches.py)")
    ap.add_argument("--disable-sim", action="store_true", help="fsl_official ablation: SIM is identity on F' (needs patches/ablation_switches.py)")
    ap.add_argument(
        "--pseudo-domain-triplet",
        action="store_true",
        help="fsl_official only (proposal): triplet over pseudo-domains (bona fide = 1 class, each attack species = 1 class); "
        "see seminar2/lanes/kiet/bonus/pseudo_domain/pseudo_domain.py. Off by default: the loss is the released FSL one.",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    train_and_evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
