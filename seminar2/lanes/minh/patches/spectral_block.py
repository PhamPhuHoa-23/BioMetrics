"""E3 lightweight FSL: global spectral filter block instead of ResBlock2, decoders 2 and 3 skipped at inference.

Official UniDefense FSL (commit 6213c4e, model/fsl.py) closes with `self.emb_block2 = ResBlock2(...)` (two 3x3 convs of
512 channels, 4.72M parameters). The switch replaces it by GlobalSpectralBlock, the block the self-implemented model calls V5
(seminar2/models/fsl_core.py, head_mode "spec_8x8"): a learned complex filter per (channel, frequency) applied to rfft2 of the
8x8 feature map, then two 1x1 convs with batch norm and an identity shortcut (0.567M parameters, GFNet / FNO style).

Two keywords, read in FSL.__init__ (keyword first, environment variable as fallback):
  spectral_block / FSL_SPECTRAL_BLOCK=1   use GlobalSpectralBlock as emb_block2. Default off: the model is the released code.
  skip_dec_eval  / FSL_SKIP_DEC_EVAL=1    in eval mode compute dec_block1 only. Its output feeds SIM; dec_block2 and dec_block3 feed
      only the training losses (their output is read through `im_gray_ds` and `loss_dict`, both inside `if self.training`), so the
      logits are unchanged (tested) and only the cost drops. Training never takes this path. Default: follows spectral_block.
The DFM pseudo-forward (mc_mask) reuses self.emb_block2, so the spectral block is also used there.

Apply after ablation_switches.py / sim_per_sample.py or alone, in any order (it touches different lines); idempotent; fails
loudly on upstream drift.
  python seminar2/lanes/minh/patches/spectral_block.py /path/to/UniDefense
"""
import sys
from pathlib import Path

MARK = "# [spectral_block]"

BLOCK = f'''class GlobalSpectralBlock(nn.Module):  {MARK}
    """Global frequency filter block: W * rfft2(x), 1x1 channel mixing, identity shortcut (from seminar2/models/fsl_core.py)."""

    def __init__(self, channels, spatial_size, init_noise=0.02):
        super().__init__()
        self.channels = channels
        self.spatial_size = spatial_size
        w = torch.zeros(channels, spatial_size, spatial_size // 2 + 1, 2)
        w[..., 0] = 1.0
        self.filt = nn.Parameter(w + float(init_noise) * torch.randn_like(w))
        self.mix1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.mix2 = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x):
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


'''

PATCHES = [
    ("class FSL(nn.Module):\n",
     BLOCK + "class FSL(nn.Module):\n"),
    ("        self.emb_block2 = ResBlock2(mid_depth, enc_norm, affine, activation)\n",
     f"        {MARK} E3 switches: spectral decision block, decoders 2 and 3 skipped at inference\n"
     "        self.spectral_block = bool(kwargs.get(\"spectral_block\", __import__(\"os\").environ.get(\"FSL_SPECTRAL_BLOCK\", \"0\") == \"1\"))\n"
     "        self.skip_dec_eval = bool(kwargs.get(\"skip_dec_eval\", self.spectral_block or __import__(\"os\").environ.get(\"FSL_SKIP_DEC_EVAL\", \"0\") == \"1\"))\n"
     "        if self.spectral_block:\n"
     "            self.emb_block2 = GlobalSpectralBlock(512, 8)\n"
     "        else:\n"
     "            self.emb_block2 = ResBlock2(mid_depth, enc_norm, affine, activation)\n"),
    ("        dec_feat2 = self.dec_block2(dec_feat1)\n"
     "        dec_feat3 = self.dec_block3(dec_feat2)\n",
     f"        dec_feat3 = None  {MARK}\n"
     "        if self.training or not self.skip_dec_eval:\n"
     "            dec_feat2 = self.dec_block2(dec_feat1)\n"
     "            dec_feat3 = self.dec_block3(dec_feat2)\n"),
    ("        im_gray_ds = F.interpolate(im_gray, dec_feat3.shape[-2:], mode='bilinear', align_corners=True)\n",
     "        im_gray_ds = None if dec_feat3 is None else F.interpolate(im_gray, dec_feat3.shape[-2:], mode='bilinear', align_corners=True)\n"),
]


def apply(repo) -> list[str]:
    p = Path(repo) / "model" / "fsl.py"
    s = p.read_text(encoding="utf-8")
    if MARK in s:
        missing = [new for _, new in PATCHES if new not in s]
        if missing:
            sys.exit(f"SPECTRAL BLOCK PATCH: {p} partly patched, missing {len(missing)} edit(s)")
        return [f"already patched: {p}"]
    msgs = []
    for old, new in PATCHES:
        n = s.count(old)
        if n != 1:
            sys.exit(f"SPECTRAL BLOCK PATCH FAILED {p}: expected 1 match, found {n}: {old.strip()[:60]!r}")
        s = s.replace(old, new, 1)
        msgs.append(f"patched: {old.strip()[:60]!r}")
    p.write_text(s, encoding="utf-8")
    return msgs


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python spectral_block.py /path/to/UniDefense")
    print("\n".join(apply(sys.argv[1])))
