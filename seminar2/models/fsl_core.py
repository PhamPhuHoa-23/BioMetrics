"""Standalone PyTorch implementation of Frequency Shortcut Learning (Cao & Ma, WACV 2025)
and controlled architectural improvements for Face Anti-Spoofing (FAS).

Cleanly separated from the author's submodule `docs/UniDefense` (commit 6213c4e) so the
group can benchmark both:
  - Official patched UniDefense FSL (reproduction parity), and
  - Self-implemented core + improved variants (Final Project C3 + bonus ablations).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.transforms.functional import rgb_to_grayscale


def build_dfm_discs(size: int = 16, mode: str = "official_8") -> torch.Tensor:
    """Build binary frequency band masks (1 = keep, 0 = mask) centered at (size//2, size//2).

    Modes:
      - "official_8": rings l1 = 1..8 (8 masks, covers 142/256 bins; leaves DC and 113 high-freq corners unmasked).
      - "full_12": official 8 rings + 4 paired rim masks covering l1 = 9..16 (12 masks, covers all 255/256 non-DC bins).
    """
    center = size // 2
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    l1 = (yy - center).abs() + (xx - center).abs()

    discs: list[torch.Tensor] = []
    for r in range(1, 9):
        discs.append((l1 != r).float())

    if mode == "official_8":
        return torch.stack(discs, dim=0)
    if mode == "full_12":
        for r in range(9, 17, 2):
            discs.append(((l1 != r) & (l1 != (r + 1))).float())
        return torch.stack(discs, dim=0)
    raise ValueError(f"Unknown DFM disc mode: {mode!r}")


def patchify_2d(tensor: torch.Tensor, patch_size: int = 16) -> torch.Tensor:
    """Split (N, C, H, W) into non-overlapping patches (N, num_patches, C, P, P)."""
    n, c, h, w = tensor.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"Spatial size ({h}, {w}) not divisible by patch_size={patch_size}")
    ph, pw = h // patch_size, w // patch_size
    x = tensor.view(n, c, ph, patch_size, pw, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5).reshape(n, ph * pw, c, patch_size, patch_size)
    return x


def patch_frequency_loss(
    recon_gray: torch.Tensor,
    target_gray: torch.Tensor,
    *,
    patch_size: int = 16,
    freq_norm: str = "ortho",
) -> torch.Tensor:
    """Per-sample patch-level frequency reconstruction loss with detached hard-frequency focus.

    Matches Cao & Ma (WACV 2025) official implementation:
      diff = |Re(F(P(X_hat))) - Re(F(P(X_tilde)))| + |Im(...) - Im(...)|
      W = clamp(detach(diff) / max_per_patch(diff), 0, 1)
      loss = mean((1 + W) * diff) per sample -> shape (N,).
    """
    rec_f = torch.fft.fft2(patchify_2d(recon_gray, patch_size), norm=freq_norm)
    tgt_f = torch.fft.fft2(patchify_2d(target_gray, patch_size), norm=freq_norm)
    diff = torch.abs(rec_f.real - tgt_f.real) + torch.abs(rec_f.imag - tgt_f.imag)
    with torch.no_grad():
        denom = diff.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        weight = (diff / denom).clamp(0.0, 1.0)
    focused = (1.0 + weight) * diff
    return focused.mean(dim=(-4, -3, -2, -1))


class SoftMarginTripletLoss(nn.Module):
    """Soft-margin triplet loss over batch embeddings.

    Modes:
      - "official": unnormalized Euclidean distance sum (parity with UniDefense OriginalTripletLoss).
      - "cosine_norm": L2-normalized Euclidean distance mean (scale-invariant across batch sizes).
    """

    def __init__(self, mode: str = "official") -> None:
        super().__init__()
        if mode not in ("official", "cosine_norm"):
            raise ValueError(f"Unsupported triplet mode: {mode!r}")
        self.mode = mode
        self.margin = nn.SoftMarginLoss()

    def forward(self, feats: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.mode == "cosine_norm":
            feats = F.normalize(feats, p=2, dim=-1)
        dist_mat = torch.cdist(feats, feats, p=2).clamp(min=1e-12)
        n = labels.shape[0]
        eye = torch.eye(n, device=labels.device, dtype=torch.bool)
        same = labels.unsqueeze(0).eq(labels.unsqueeze(1)) & (~eye)
        diff = labels.unsqueeze(0).ne(labels.unsqueeze(1))

        if self.mode == "official":
            pos_sum = (dist_mat * same.float()).sum(dim=1)
            neg_sum = (dist_mat * diff.float()).sum(dim=1)
        else:
            pos_cnt = same.float().sum(dim=1).clamp(min=1.0)
            neg_cnt = diff.float().sum(dim=1).clamp(min=1.0)
            pos_sum = (dist_mat * same.float()).sum(dim=1) / pos_cnt
            neg_sum = (dist_mat * diff.float()).sum(dim=1) / neg_cnt

        y = torch.ones_like(pos_sum)
        return self.margin(neg_sum - pos_sum, y)


class _DecoderStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, final_out_ch: int | None = None) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(out_ch, out_ch, 3, stride=2, padding=1, output_padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.ReLU(inplace=True),
        ]
        if final_out_ch is not None:
            layers.append(nn.Conv2d(out_ch, final_out_ch, 3, stride=1, padding=1, bias=False))
            layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DownsampleResBlock(nn.Module):
    """512-channel strided residual block (16x16 -> 8x8), matching FSL ResBlock1."""

    def __init__(self, in_ch: int = 256, out_ch: int = 512) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.skip(x))


class _SpatialResBlock(nn.Module):
    """Standard 512-channel residual block at 8x8 (4.7M params), matching FSL ResBlock2."""

    def __init__(self, ch: int = 512) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, stride=1, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(ch)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + x)


class GlobalSpectralBlock(nn.Module):
    """Lightweight global frequency filter block (original V5 / GFNet-style).

    Replaces heavy 3x3 convolutions with per-(channel, frequency) complex modulation
    `W * rfft2(x)` initialized around the identity (`1 + 0.02 * N(0, 1)`) followed by
    1x1 channel mixing. At 512 channels / 8x8: 0.57M params vs 4.72M for ResBlock2 (-88%).
    """

    def __init__(self, channels: int, spatial_size: int, *, init_noise: float = 0.02) -> None:
        super().__init__()
        self.channels = channels
        self.spatial_size = spatial_size
        w = torch.zeros(channels, spatial_size, spatial_size // 2 + 1, 2)
        w[..., 0] = 1.0  # start as the identity filter (original V5)
        self.filt = nn.Parameter(w + float(init_noise) * torch.randn_like(w))
        self.mix1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.mix2 = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        freq = torch.fft.rfft2(x, norm="ortho")
        filt = torch.view_as_complex(self.filt)
        if filt.shape[-2:] != freq.shape[-2:]:
            real_r = F.interpolate(filt.real.unsqueeze(0), size=freq.shape[-2:], mode="bilinear", align_corners=False)[0]
            imag_r = F.interpolate(filt.imag.unsqueeze(0), size=freq.shape[-2:], mode="bilinear", align_corners=False)[0]
            filt = torch.complex(real_r, imag_r)
        y = torch.fft.irfft2(freq * filt, s=(h, w), norm="ortho")
        y = self.act(self.norm1(self.mix1(y)))
        y = self.norm2(self.mix2(y))
        return self.act(y + x)


@dataclass
class FSLConfig:
    num_classes: int = 2
    mid_depth: int = 256
    drop_rate: float = 0.5
    freq_norm: str = "ortho"
    patch_size: int = 16
    mc_steps: int = 3
    dfm_prob: float = 0.5
    dfm_mode: str = "official_8"       # "official_8" | "full_12" | "off"
    sim_mode: str = "official"         # "official" | "magnitude_sample" | "off"
    head_mode: str = "resblock"        # "resblock" | "spec_8x8"
    prune_inference_decoder: bool = False
    use_freq_loss: bool = True
    use_triplet_loss: bool = True
    triplet_mode: str = "official"     # "official" | "cosine_norm"
    sim_warmup_steps: int = 500


class FSLCore(nn.Module):
    """Standalone self-implemented Frequency Shortcut Learning model."""

    def __init__(self, cfg: FSLConfig | None = None, pretrained_path: str | Path | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FSLConfig()
        c = self.cfg

        # 1. Encoder: first 3 stages of ResNet-18 (ImageNet pretrained when path provided)
        backbone = resnet18(weights=None)
        if pretrained_path is not None and Path(pretrained_path).exists():
            state = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            backbone.load_state_dict(state, strict=False)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        # 2. Frequency-aware grayscale decoder (3 stages: 16->32->64->128; upsampled to 128 or 256)
        self.dec_block1 = _DecoderStage(c.mid_depth, 128)
        self.dec_block2 = _DecoderStage(128, 64)
        self.dec_block3 = _DecoderStage(64, 32, final_out_ch=1)

        # 3. SIM projections
        self.theta = nn.Sequential(
            nn.Conv2d(128, c.mid_depth, 1, bias=False),
            nn.BatchNorm2d(c.mid_depth),
            nn.ReLU(inplace=True),
        )
        self.phi = nn.Sequential(
            nn.Conv2d(128, c.mid_depth, 1, bias=False),
            nn.BatchNorm2d(c.mid_depth),
            nn.ReLU(inplace=True),
        )
        self.register_buffer("cur_step", torch.zeros(1, dtype=torch.long))

        # 4. DFM disc bank
        disc_mode = "official_8" if c.dfm_mode == "off" else c.dfm_mode
        self.register_buffer("discs", build_dfm_discs(16, mode=disc_mode))

        # 5. Decision head (ResBlock2 4.7M params vs lightweight V5 GlobalSpectralBlock 0.57M params)
        self.emb_block1 = _DownsampleResBlock(c.mid_depth, 512)
        if c.head_mode == "resblock":
            self.emb_block2: nn.Module = _SpatialResBlock(512)
        elif c.head_mode == "spec_8x8":
            self.emb_block2 = GlobalSpectralBlock(512, 8, init_noise=0.02)
        else:
            raise ValueError(f"Unknown head_mode: {c.head_mode!r}")

        self.bottleneck = nn.BatchNorm1d(512)
        self.bottleneck.bias.requires_grad_(False)
        nn.init.constant_(self.bottleneck.weight, 1.0)
        nn.init.constant_(self.bottleneck.bias, 0.0)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=c.drop_rate)
        self.classifier = nn.Linear(512, c.num_classes)
        nn.init.normal_(self.classifier.weight, 0.0, 0.01)
        nn.init.zeros_(self.classifier.bias)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        h = self.layer1(h)
        ext_feat2 = self.layer2(h)
        ext_feat3 = self.layer3(ext_feat2)
        return ext_feat2, ext_feat3

    def _compute_sim_weights(
        self,
        ext_feat2: torch.Tensor,
        dec_feat1: torch.Tensor,
        target_hw: tuple[int, int],
    ) -> torch.Tensor | None:
        if self.cfg.sim_mode == "off":
            return None
        e_ds = self.theta(F.interpolate(ext_feat2.detach(), size=target_hw, mode="bilinear", align_corners=True))
        d_ds = self.phi(F.interpolate(dec_feat1.detach(), size=target_hw, mode="bilinear", align_corners=True))

        e_f = torch.fft.rfft2(e_ds, norm=self.cfg.freq_norm)
        d_f = torch.fft.rfft2(d_ds, norm=self.cfg.freq_norm)

        if self.cfg.sim_mode == "official":
            e_cat = torch.cat([e_f.real, e_f.imag], dim=1)
            d_cat = torch.cat([d_f.real, d_f.imag], dim=1)
            resi = torch.abs(e_cat - d_cat).mean(dim=(-2, -1))
            resi = torch.softmax(resi, dim=-1)
            resi = resi / resi.max().clamp(min=1e-12)
            return 1.0 - resi  # (N, 2C)

        if self.cfg.sim_mode == "magnitude_sample":
            diff = e_f - d_f
            mag = torch.sqrt(diff.real.pow(2) + diff.imag.pow(2) + 1e-12)
            denom = mag.amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-12)
            return 1.0 - (mag / denom)  # (N, C, H, W//2+1) real gate preserving complex phase

        raise ValueError(f"Unknown sim_mode: {self.cfg.sim_mode!r}")

    def _apply_sim(self, corr: torch.Tensor | None, feat: torch.Tensor) -> torch.Tensor:
        if corr is None:
            return feat
        step = int(self.cur_step.item())
        w_steps = self.cfg.sim_warmup_steps
        if w_steps > 0 and step <= w_steps:
            alpha = (-math.cos(step / float(w_steps) * math.pi) + 1.0) / 2.0 + 1e-3
        else:
            alpha = 1.0

        f_c = torch.fft.rfft2(feat, norm=self.cfg.freq_norm)
        if self.cfg.sim_mode == "official":
            f_cat = torch.cat([f_c.real, f_c.imag], dim=1)
            mod_cat = corr.unsqueeze(-1).unsqueeze(-1) * f_cat
            re, im = torch.tensor_split(mod_cat, 2, dim=1)
            att = torch.fft.irfft2(torch.complex(re, im), s=feat.shape[-2:], norm=self.cfg.freq_norm)
        else:
            att = torch.fft.irfft2(corr * f_c, s=feat.shape[-2:], norm=self.cfg.freq_norm)
        return feat + alpha * att

    def _classify_from_modulated(self, att_feat: torch.Tensor) -> torch.Tensor:
        h = self.emb_block1(att_feat)
        h = self.emb_block2(h)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        h = self.dropout(self.act(self.bottleneck(h)))
        return self.classifier(h)

    @torch.no_grad()
    def _select_dfm_mask(
        self,
        ext_feat3: torch.Tensor,
        corr: torch.Tensor | None,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        ext_freq = torch.fft.fftshift(torch.fft.fft2(ext_feat3, norm=self.cfg.freq_norm))
        n_discs = int(self.discs.shape[0])
        k = min(int(self.cfg.mc_steps), n_discs)
        chosen_pool = np.random.choice(n_discs, k, replace=False)
        cand_masks = self.discs[chosen_pool]  # (K, H, W)
        if cand_masks.shape[-2:] != ext_freq.shape[-2:]:
            cand_masks = F.interpolate(
                cand_masks.unsqueeze(1), size=ext_freq.shape[-2:], mode="nearest"
            ).squeeze(1)

        was_training = self.training
        self.eval()
        losses: list[torch.Tensor] = []
        for i in range(k):
            m = cand_masks[i].unsqueeze(0).unsqueeze(0)
            masked_f = torch.fft.ifftshift(ext_freq * m)
            masked_x = torch.fft.ifft2(masked_f, norm=self.cfg.freq_norm).real
            logits = self._classify_from_modulated(self._apply_sim(corr, masked_x))
            losses.append(F.cross_entropy(logits, targets, reduction="none"))
        if was_training:
            self.train()

        stacked = torch.stack(losses, dim=0)  # (K, N)
        best_idx = torch.argmax(stacked, dim=0)  # (N,)
        return cand_masks[best_idx]  # (N, H, W)

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None) -> dict[str, Any]:
        ext_feat2, ext_feat3 = self.encode(x)

        need_dec1 = (self.cfg.sim_mode != "off") or (self.training and self.cfg.use_freq_loss)
        need_full_dec = (
            (self.training and self.cfg.use_freq_loss)
            or ((not self.training) and (not self.cfg.prune_inference_decoder) and self.cfg.use_freq_loss)
        )

        dec_feat1 = self.dec_block1(ext_feat3) if need_dec1 else None
        dec_feat3: torch.Tensor | None = None
        if need_full_dec:
            assert dec_feat1 is not None
            dec_feat2 = self.dec_block2(dec_feat1)
            dec_feat3 = self.dec_block3(dec_feat2)

        corr = (
            self._compute_sim_weights(ext_feat2, dec_feat1, (ext_feat3.shape[-2], ext_feat3.shape[-1]))
            if (self.cfg.sim_mode != "off" and dec_feat1 is not None)
            else None
        )

        loss_dict: dict[str, Any] = {}
        masked_ext = ext_feat3

        if self.training:
            self.cur_step += 1
            if self.cfg.use_triplet_loss:
                loss_dict["triplet_feat"] = ext_feat3.mean(dim=(-2, -1))

            if self.cfg.use_freq_loss and dec_feat3 is not None:
                im_gray = rgb_to_grayscale(x)
                im_gray_ds = F.interpolate(im_gray, size=dec_feat3.shape[-2:], mode="bilinear", align_corners=True)
                loss_dict["freq"] = patch_frequency_loss(
                    dec_feat3, im_gray_ds, patch_size=self.cfg.patch_size, freq_norm=self.cfg.freq_norm
                )

            if self.cfg.dfm_mode != "off" and targets is not None and np.random.rand() < self.cfg.dfm_prob:
                freq_mask = self._select_dfm_mask(ext_feat3, corr, targets).unsqueeze(1)
                ext_freq = torch.fft.fftshift(torch.fft.fft2(ext_feat3, norm=self.cfg.freq_norm))
                masked_f = torch.fft.ifftshift(ext_freq * freq_mask)
                masked_ext = torch.fft.ifft2(masked_f, norm=self.cfg.freq_norm).real

        att_feat = self._apply_sim(corr, masked_ext)
        cls_out = self._classify_from_modulated(att_feat)
        return {"cls_out": cls_out, "loss_dict": loss_dict}


def build_fsl_model(variant: str = "fsl_core", pretrained_path: str | Path | None = None) -> FSLCore:
    """Factory for parity core, evidence-backed lightweight improved core, and controlled ablations."""
    presets: dict[str, FSLConfig] = {
        "fsl_core": FSLConfig(),
        "fsl_core_pruned": FSLConfig(prune_inference_decoder=True),
        "fsl_ablation_base": FSLConfig(
            dfm_mode="off",
            sim_mode="off",
            use_freq_loss=False,
            use_triplet_loss=False,
            prune_inference_decoder=True,
        ),
        "fsl_k4": FSLConfig(mc_steps=4, prune_inference_decoder=True),
        "fsl_no_dfm": FSLConfig(dfm_mode="off", prune_inference_decoder=True),
        "fsl_no_sim": FSLConfig(sim_mode="off", prune_inference_decoder=True),
        "fsl_v1_rim": FSLConfig(dfm_mode="full_12", prune_inference_decoder=True),
        "fsl_v2_sim": FSLConfig(sim_mode="magnitude_sample", prune_inference_decoder=True),
        "fsl_v5_spec8": FSLConfig(head_mode="spec_8x8", prune_inference_decoder=True),
        # Evidence-backed lightweight core:
        #   - Inference decoder pruning (-16.7% GFLOPs, 0 logit diff)
        #   - Per-sample phase-preserving SIM (eliminates batch-size leakage & phase distortion)
        #   - Original V5 lightweight GlobalSpectralBlock replacing 4.7M ResBlock2 (7.87M params, 4.81 GFLOPs)
        "fsl_improved": FSLConfig(
            mc_steps=3,
            dfm_mode="official_8",
            sim_mode="magnitude_sample",
            head_mode="spec_8x8",
            prune_inference_decoder=True,
            triplet_mode="official",
        ),
    }
    if variant not in presets:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(presets)}")
    return FSLCore(presets[variant], pretrained_path=pretrained_path)
