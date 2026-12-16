"""Method-hunt candidate variants built cleanly on top of standalone FSLCore.

Each variant targets a measured failure mechanism of original FSL (Cao & Ma, WACV 2025)
under single-source synthetic-to-real transfer (`SynthASpoof -> Unidata/Axon + NUAA`)
while keeping single-image batch-size invariance (`sim_mode="magnitude_sample"`) and
pruned inference decoders (`prune_inference_decoder=True`):

  1. `fsl_chroma`    (Chroma-Luma Dual-Spectrum): YCbCr dual-band spectral reconstruction
                     + zero-init early chroma high-frequency residual.
  2. `fsl_ampmix`    (Continuous Amplitude-Mix): Same-label continuous 2D amplitude
                     interpolation keeping Fourier phase intact at layer1 & layer3
                     instead of discrete binary DFM masks (+0 inference cost).
  3. `fsl_cdc`       (Early Central-Difference Residual): Parallel learnable CDC
                     micro-texture branch fused via zero-init gates into layer2/layer3.
  4. `fsl_ibn_sam`   (IBN-Flat Hyperspherical FSL): Half-IN / Half-BN in layer1-2 +
                     cosine margin classifier + Sharpness-Aware Minimization (+0 test cost).
  5. `fsl_patchspec` (Patch-Spectral Consistency): 2x2 patch-local 2D FFT deviation
                     attention + live cross-patch spectral variance regularization.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fsl_core import (
    FSLConfig,
    FSLCore,
    _DecoderStage,
    patch_frequency_loss,
    rgb_to_grayscale,
)


def _rgb_norm_to_ycbcr(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert [-1, 1] RGB tensor (N, 3, H, W) to Y, Cb, Cr each (N, 1, H, W)."""
    rgb = (x * 0.5 + 0.5).clamp(0.0, 1.0)
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y, cb, cr


class ChromaLumaFSL(FSLCore):
    """YCbCr dual-band frequency reconstruction + zero-init early chroma high-freq residual."""

    def __init__(
        self,
        cfg: FSLConfig | None = None,
        pretrained_path: str | Path | None = None,
        chroma_loss_weight: float = 0.5,
    ) -> None:
        super().__init__(cfg or FSLConfig(sim_mode="magnitude_sample", prune_inference_decoder=True), pretrained_path)
        self.chroma_loss_weight = float(chroma_loss_weight)
        # Replace final 1-ch grayscale decoder head with 3-ch [Y, Cb, Cr] head (pruned at eval)
        self.dec_block3 = _DecoderStage(64, 32, final_out_ch=3)
        # Early high-pass chroma micro-texture adapter fused into conv1 output (64 x 128 x 128)
        self.chroma_stem = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
        )
        self.chroma_gamma = nn.Parameter(torch.zeros(1))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, cb, cr = _rgb_norm_to_ycbcr(x)
        chroma = torch.cat([cb, cr], dim=1)
        chroma_hp = chroma - F.avg_pool2d(chroma, kernel_size=3, stride=1, padding=1)
        h = self.bn1(self.conv1(x)) + self.chroma_gamma * self.chroma_stem(chroma_hp)
        h = self.maxpool(self.relu(h))
        h = self.layer1(h)
        ext_feat2 = self.layer2(h)
        ext_feat3 = self.layer3(ext_feat2)
        return ext_feat2, ext_feat3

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
            dec_feat3 = self.dec_block3(self.dec_block2(dec_feat1))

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
                y, cb, cr = _rgb_norm_to_ycbcr(x)
                tgt_size = dec_feat3.shape[-2:]
                y_ds = F.interpolate(y, size=tgt_size, mode="bilinear", align_corners=True)
                cb_ds = F.interpolate(cb, size=tgt_size, mode="bilinear", align_corners=True)
                cr_ds = F.interpolate(cr, size=tgt_size, mode="bilinear", align_corners=True)
                lf_y = patch_frequency_loss(dec_feat3[:, 0:1], y_ds, patch_size=self.cfg.patch_size, freq_norm=self.cfg.freq_norm)
                lf_cb = patch_frequency_loss(dec_feat3[:, 1:2], cb_ds, patch_size=self.cfg.patch_size, freq_norm=self.cfg.freq_norm)
                lf_cr = patch_frequency_loss(dec_feat3[:, 2:3], cr_ds, patch_size=self.cfg.patch_size, freq_norm=self.cfg.freq_norm)
                loss_dict["freq"] = lf_y + self.chroma_loss_weight * (lf_cb + lf_cr)
            if self.cfg.dfm_mode != "off" and targets is not None and np.random.rand() < self.cfg.dfm_prob:
                freq_mask = self._select_dfm_mask(ext_feat3, corr, targets).unsqueeze(1)
                ext_freq = torch.fft.fftshift(torch.fft.fft2(ext_feat3, norm=self.cfg.freq_norm))
                masked_ext = torch.fft.ifft2(torch.fft.ifftshift(ext_freq * freq_mask), norm=self.cfg.freq_norm).real

        cls_out = self._classify_from_modulated(self._apply_sim(corr, masked_ext))
        return {"cls_out": cls_out, "loss_dict": loss_dict}


class AmpMixFSL(FSLCore):
    """Continuous same-label 2D Fourier amplitude mixing keeping phase intact (+0 test cost)."""

    def __init__(
        self,
        cfg: FSLConfig | None = None,
        pretrained_path: str | Path | None = None,
        mix_prob: float = 0.7,
        beta_alpha: float = 0.4,
    ) -> None:
        base_cfg = cfg or FSLConfig(
            dfm_mode="off",
            sim_mode="magnitude_sample",
            prune_inference_decoder=True,
        )
        super().__init__(base_cfg, pretrained_path)
        self.mix_prob = float(mix_prob)
        self.beta_alpha = float(beta_alpha)

    def _same_label_perm(self, targets: torch.Tensor) -> torch.Tensor:
        n = targets.shape[0]
        perm = torch.arange(n, device=targets.device)
        for cls_val in torch.unique(targets):
            idx = torch.where(targets == cls_val)[0]
            if idx.numel() > 1:
                perm[idx] = idx[torch.randperm(idx.numel(), device=targets.device)]
        return perm

    def _amp_mix(self, feat: torch.Tensor, perm: torch.Tensor, low_freq_only: bool = False) -> torch.Tensor:
        f_c = torch.fft.rfft2(feat, norm=self.cfg.freq_norm)
        amp = torch.sqrt(f_c.real.pow(2) + f_c.imag.pow(2) + 1e-12)
        phase = f_c / amp.clamp(min=1e-12)
        lam_np = np.random.beta(self.beta_alpha, self.beta_alpha, size=(feat.shape[0], 1, 1, 1)).astype(np.float32)
        lam = torch.from_numpy(lam_np).to(device=feat.device, dtype=feat.dtype)
        amp_partner = amp[perm]
        if low_freq_only:
            # Mix only low-frequency style band (top-left & bottom-left corners of rfft2)
            h, w2 = amp.shape[-2], amp.shape[-1]
            rh = max(1, int(round(h * 0.25)))
            rw = max(1, int(round(w2 * 0.35)))
            mask = torch.zeros((1, 1, h, w2), device=feat.device, dtype=feat.dtype)
            mask[:, :, :rh, :rw] = 1.0
            mask[:, :, -rh:, :rw] = 1.0
            amp_mix = amp * (1.0 - lam * mask) + amp_partner * (lam * mask)
        else:
            amp_mix = (1.0 - lam) * amp + lam * amp_partner
        return torch.fft.irfft2(amp_mix * phase, s=feat.shape[-2:], norm=self.cfg.freq_norm)

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None) -> dict[str, Any]:
        h = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        h = self.layer1(h)
        do_mix = self.training and targets is not None and targets.shape[0] > 1 and (np.random.rand() < self.mix_prob)
        perm = self._same_label_perm(targets) if do_mix else None
        if do_mix and perm is not None:
            h = self._amp_mix(h, perm, low_freq_only=True)
        ext_feat2 = self.layer2(h)
        ext_feat3 = self.layer3(ext_feat2)

        need_dec1 = (self.cfg.sim_mode != "off") or (self.training and self.cfg.use_freq_loss)
        need_full_dec = (
            (self.training and self.cfg.use_freq_loss)
            or ((not self.training) and (not self.cfg.prune_inference_decoder) and self.cfg.use_freq_loss)
        )
        dec_feat1 = self.dec_block1(ext_feat3) if need_dec1 else None
        dec_feat3 = self.dec_block3(self.dec_block2(dec_feat1)) if need_full_dec else None
        corr = (
            self._compute_sim_weights(ext_feat2, dec_feat1, (ext_feat3.shape[-2], ext_feat3.shape[-1]))
            if (self.cfg.sim_mode != "off" and dec_feat1 is not None)
            else None
        )

        loss_dict: dict[str, Any] = {}
        mod_in = ext_feat3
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
            if do_mix and perm is not None:
                mod_in = self._amp_mix(ext_feat3, perm, low_freq_only=False)

        cls_out = self._classify_from_modulated(self._apply_sim(corr, mod_in))
        return {"cls_out": cls_out, "loss_dict": loss_dict}


class Conv2dCDC(nn.Module):
    """Central Difference Convolution (Yu et al., CVPR 2020) with learnable theta in (0, 1)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        theta_init: float = 0.7,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        logit_init = math.log(theta_init / max(1e-4, 1.0 - theta_init))
        self.theta_logit = nn.Parameter(torch.tensor(logit_init, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_normal = self.conv(x)
        theta = torch.sigmoid(self.theta_logit)
        kernel_sum = self.conv.weight.sum(dim=(-2, -1), keepdim=True)
        out_diff = F.conv2d(x, kernel_sum, bias=None, stride=self.conv.stride, padding=0)
        return out_normal - theta * out_diff


class EarlyCDCFSL(FSLCore):
    """Parallel Central Difference micro-texture branch fused via zero-init gates into layer2/layer3."""

    def __init__(
        self,
        cfg: FSLConfig | None = None,
        pretrained_path: str | Path | None = None,
    ) -> None:
        super().__init__(cfg or FSLConfig(sim_mode="magnitude_sample", prune_inference_decoder=True), pretrained_path)
        self.cdc_s1 = nn.Sequential(
            Conv2dCDC(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Conv2dCDC(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Conv2dCDC(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.cdc_proj2 = nn.Conv2d(128, 128, kernel_size=1, bias=False)
        self.cdc_proj3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False)
        self.cdc_gamma2 = nn.Parameter(torch.zeros(1))
        self.cdc_gamma3 = nn.Parameter(torch.zeros(1))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        h = self.layer1(h)
        ext_feat2 = self.layer2(h)
        cdc_32 = self.cdc_s1(x)
        if cdc_32.shape[-2:] != ext_feat2.shape[-2:]:
            cdc_32 = F.interpolate(cdc_32, size=ext_feat2.shape[-2:], mode="bilinear", align_corners=False)
        ext_feat2 = ext_feat2 + self.cdc_gamma2 * self.cdc_proj2(cdc_32)
        ext_feat3 = self.layer3(ext_feat2) + self.cdc_gamma3 * self.cdc_proj3(cdc_32)
        return ext_feat2, ext_feat3


class IBN2d(nn.Module):
    """Half InstanceNorm2d + Half BatchNorm2d (Pan et al., ECCV 2018 IBN-a)."""

    def __init__(self, num_channels: int, src_bn: nn.BatchNorm2d | None = None) -> None:
        super().__init__()
        self.half = num_channels // 2
        self.in_norm = nn.InstanceNorm2d(self.half, affine=True)
        self.bn_norm = nn.BatchNorm2d(num_channels - self.half)
        if src_bn is not None:
            with torch.no_grad():
                self.in_norm.weight.copy_(src_bn.weight[: self.half])
                self.in_norm.bias.copy_(src_bn.bias[: self.half])
                self.bn_norm.weight.copy_(src_bn.weight[self.half :])
                self.bn_norm.bias.copy_(src_bn.bias[self.half :])
                if src_bn.running_mean is not None and self.bn_norm.running_mean is not None:
                    self.bn_norm.running_mean.copy_(src_bn.running_mean[self.half :])
                if src_bn.running_var is not None and self.bn_norm.running_var is not None:
                    self.bn_norm.running_var.copy_(src_bn.running_var[self.half :])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.half, x.shape[1] - self.half], dim=1)
        return torch.cat([self.in_norm(x1), self.bn_norm(x2)], dim=1)


class CosineMarginHead(nn.Module):
    """Hyperspherical AM-Softmax head (`s * (cos - m)` on target class during training)."""

    def __init__(self, in_features: int, num_classes: int = 2, scale: float = 16.0, margin: float = 0.2) -> None:
        super().__init__()
        self.scale = float(scale)
        self.margin = float(margin)
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        cos = F.linear(F.normalize(x, dim=1), F.normalize(self.weight, dim=1))
        if self.training and targets is not None:
            one_hot = F.one_hot(targets, num_classes=cos.shape[1]).to(cos.dtype)
            cos = cos - one_hot * self.margin
        return self.scale * cos


class IBNFlatFSL(FSLCore):
    """IBN-a in layer1-2 + Cosine Margin Classifier + SAM flat-minima flag (+0 test cost)."""

    prefers_sam: bool = True
    sam_rho: float = 0.05

    def __init__(
        self,
        cfg: FSLConfig | None = None,
        pretrained_path: str | Path | None = None,
    ) -> None:
        super().__init__(cfg or FSLConfig(sim_mode="magnitude_sample", prune_inference_decoder=True), pretrained_path)
        for stage in (self.layer1, self.layer2):
            for block in stage:
                if hasattr(block, "bn1") and isinstance(block.bn1, nn.BatchNorm2d):
                    block.bn1 = IBN2d(block.bn1.num_features, src_bn=block.bn1)
        self.classifier = CosineMarginHead(512, self.cfg.num_classes, scale=16.0, margin=0.2)
        self._active_targets: torch.Tensor | None = None

    def _classify_from_modulated(self, att_feat: torch.Tensor) -> torch.Tensor:
        h = self.emb_block1(att_feat)
        h = self.emb_block2(h)
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        h = self.dropout(self.act(self.bottleneck(h)))
        return self.classifier(h, self._active_targets if self.training else None)

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None) -> dict[str, Any]:
        self._active_targets = targets
        try:
            return super().forward(x, targets=targets)
        finally:
            self._active_targets = None


class PatchSpecFSL(FSLCore):
    """2x2 patch-local 2D FFT spectral deviation attention + live cross-patch consistency loss."""

    def __init__(
        self,
        cfg: FSLConfig | None = None,
        pretrained_path: str | Path | None = None,
        cons_weight: float = 0.05,
    ) -> None:
        base_cfg = cfg or FSLConfig(
            sim_mode="magnitude_sample",
            head_mode="spec_8x8",
            prune_inference_decoder=True,
        )
        super().__init__(base_cfg, pretrained_path)
        self.cons_weight = float(cons_weight)
        c = self.cfg.mid_depth
        self.patch_attn = nn.Sequential(
            nn.Linear(c, c // 4),
            nn.ReLU(inplace=True),
            nn.Linear(c // 4, 1),
        )

    def _patch_spectral_modulate(
        self, feat: torch.Tensor, targets: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        n, c, h, w = feat.shape
        if h % 2 != 0 or w % 2 != 0:
            return feat, None
        ph, pw = h // 2, w // 2
        # Split (N, C, 2*ph, 2*pw) -> (N, 4, C, ph, pw)
        patches = feat.view(n, c, 2, ph, 2, pw).permute(0, 2, 4, 1, 3, 5).reshape(n, 4, c, ph, pw)
        spec = torch.fft.rfft2(patches, norm=self.cfg.freq_norm)
        log_amp = torch.log(torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-12) + 1e-6)  # (N, 4, C, ph, pw//2+1)

        mean_spec = log_amp.mean(dim=1, keepdim=True)
        dev = torch.abs(log_amp - mean_spec).mean(dim=(-2, -1))  # (N, 4, C)
        attn_logits = self.patch_attn(dev)  # (N, 4, 1)
        weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1).unsqueeze(-1) * 4.0  # mean 1.0 across 4 quadrants
        reweighted = (patches * (0.5 + 0.5 * weights)).view(n, 2, 2, c, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(n, c, h, w)

        aux_loss: torch.Tensor | None = None
        if self.training and targets is not None:
            live_mask = targets == 0
            if bool(live_mask.any()):
                var_live = log_amp[live_mask].var(dim=1, unbiased=False).mean()
                aux_loss = self.cons_weight * var_live
        return reweighted, aux_loss

    def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None) -> dict[str, Any]:
        ext_feat2, ext_feat3 = self.encode(x)
        need_dec1 = (self.cfg.sim_mode != "off") or (self.training and self.cfg.use_freq_loss)
        need_full_dec = (
            (self.training and self.cfg.use_freq_loss)
            or ((not self.training) and (not self.cfg.prune_inference_decoder) and self.cfg.use_freq_loss)
        )
        dec_feat1 = self.dec_block1(ext_feat3) if need_dec1 else None
        dec_feat3 = self.dec_block3(self.dec_block2(dec_feat1)) if need_full_dec else None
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
                masked_ext = torch.fft.ifft2(torch.fft.ifftshift(ext_freq * freq_mask), norm=self.cfg.freq_norm).real

        att_feat = self._apply_sim(corr, masked_ext)
        att_feat, aux_loss = self._patch_spectral_modulate(att_feat, targets)
        if aux_loss is not None:
            loss_dict["aux"] = aux_loss
        cls_out = self._classify_from_modulated(att_feat)
        return {"cls_out": cls_out, "loss_dict": loss_dict}


VARIANT_REGISTRY: dict[str, type[FSLCore]] = {
    "fsl_chroma": ChromaLumaFSL,
    "fsl_ampmix": AmpMixFSL,
    "fsl_cdc": EarlyCDCFSL,
    "fsl_ibn_sam": IBNFlatFSL,
    "fsl_patchspec": PatchSpecFSL,
}


def build_fsl_variant(variant: str, pretrained_path: str | Path | None = None) -> FSLCore:
    if variant not in VARIANT_REGISTRY:
        raise ValueError(f"Unknown FSL variant {variant!r}; choose from {sorted(VARIANT_REGISTRY)}")
    return VARIANT_REGISTRY[variant](pretrained_path=pretrained_path)
