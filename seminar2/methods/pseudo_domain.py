"""Pseudo-domain asymmetric triplet loss for single-source SynthASpoof training (proposal, not a result).

What the official FSL code does (docs/UniDefense @6213c4e):
  * FSL is trained by `engine/abstract_engine.py::train_fsl_model` (routed there by
    `seminar2/patches/apply_compat.py` patch 1), which calls `loss_criterion["ori_triplet"]`,
    i.e. `loss/triplet_loss.py::OriginalTripletLoss`, on `ext_feat3.mean([-2, -1])` (512-d,
    not normalised) with the BINARY target (0 bona fide, 1 attack). Domain identity is never
    passed to the loss, not even on OCIM: there the source domains only shape the batch
    (one real and one fake loader per domain).
  * `original_triplet_mining` uses every sample as an anchor; positives are all samples with the
    same binary label, negatives all others; per anchor it compares SUM of anchor-positive
    distances with SUM of anchor-negative distances through a soft margin
    (`SoftMarginLoss(sum_an - sum_ap, 1)` = mean softplus(sum_ap - sum_an)). So all attacks,
    whatever the medium, are pulled into ONE cluster, exactly like the bona fide faces.

Change proposed here (SSDG-style, Jia et al., CVPR 2020, "Single-Side Domain Generalization for
Face Anti-Spoofing"): bona fide faces form one class; each attack species of SynthASpoof
(print, iPad, Samsung and webcam replay = four capture media) is its own class (a pseudo-domain).
Same anchors (all samples), same soft margin, same feature, same weight. Two things differ:
  1. labels: 5 classes instead of 2, so attacks of different media are negatives of each other
     and are no longer pulled together; bona fide stays one compact class;
  2. per-anchor MEAN instead of SUM of distances, because positive and negative sets now have
     different sizes (with batch 40: a bona fide anchor has 19 positives / 20 negatives, an attack
     anchor 4 positives / 35 negatives); with sums an attack anchor would satisfy the margin
     trivially and get no gradient.
Inference is unchanged (the loss only acts in training).
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

BONAFIDE = "bonafide"


def build_domain_map(species: Iterable[str]) -> dict[str, int]:
    """bonafide -> 0, attack species sorted by name -> 1..K (deterministic for any record order)."""
    attacks = sorted({s for s in species if s != BONAFIDE})
    if not attacks:
        raise ValueError("pseudo-domain triplet needs at least one attack species")
    mapping = {BONAFIDE: 0}
    mapping.update({s: i + 1 for i, s in enumerate(attacks)})
    return mapping


class DomainLabeledDataset(torch.utils.data.Dataset):
    """Wraps a SynthASpoofZipDataset (return_metadata=False) to yield (img, label, domain_id).

    Indices are the wrapped dataset's indices, so the batch sampler built on `base.records`
    stays valid. The domain id is looked up from the record, never inferred from batch position.
    """

    def __init__(self, base, domain_map: dict[str, int] | None = None) -> None:
        self.base = base
        self.records = base.records
        self.domain_map = domain_map or build_domain_map(r.species for r in self.records)
        self.domain_ids = [self.domain_map[r.species] for r in self.records]

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base[idx][:2]
        return img, label, self.domain_ids[idx]


def euclidean_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Same formula as docs/UniDefense/loss/triplet_loss.py::euclidean_dist."""
    m, n = x.size(0), y.size(0)
    xx = torch.pow(x, 2).sum(1, keepdim=True).expand(m, n)
    yy = torch.pow(y, 2).sum(1, keepdim=True).expand(n, m).t()
    dist = xx + yy
    dist = dist - 2 * torch.matmul(x, y.t())
    return dist.clamp(min=1e-12).sqrt()


class PseudoDomainTripletLoss(nn.Module):
    """Asymmetric soft-margin triplet over pseudo-domain labels (0 = bona fide, k >= 1 = attack medium k).

    For every anchor i with at least one positive and one negative in the batch:
        loss_i = softplus(mean_{j: d_j = d_i, j != i} D_ij - mean_{j: d_j != d_i} D_ij)
    and the loss is the mean over those anchors (0 if none). With 2 labels and equal group sizes
    this is FSL's OriginalTripletLoss with sums replaced by means.
    """

    def __init__(self, normalize_feature: bool = False) -> None:
        super().__init__()
        self.normalize_feature = normalize_feature

    def forward(self, feat: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        if self.normalize_feature:
            feat = F.normalize(feat, dim=-1)
        dist = euclidean_dist(feat, feat)
        n = dist.shape[0]
        d = domains.view(-1)
        same = d.unsqueeze(0).eq(d.unsqueeze(1))
        eye = torch.eye(n, dtype=torch.bool, device=feat.device)
        pos = (same & ~eye).to(dist.dtype)
        neg = (~same).to(dist.dtype)
        n_pos = pos.sum(1)
        n_neg = neg.sum(1)
        valid = (n_pos > 0) & (n_neg > 0)
        if not bool(valid.any()):
            return dist.sum() * 0.0
        mean_ap = (dist * pos).sum(1) / n_pos.clamp(min=1)
        mean_an = (dist * neg).sum(1) / n_neg.clamp(min=1)
        return F.softplus(mean_ap - mean_an)[valid].mean()


def domain_counts(domains: Sequence[int] | torch.Tensor, n_domains: int) -> list[int]:
    """Per-domain sample count of one batch, as a fixed-length list (for logs)."""
    vals = domains.tolist() if isinstance(domains, torch.Tensor) else list(domains)
    c = Counter(int(v) for v in vals)
    return [c.get(k, 0) for k in range(n_domains)]
