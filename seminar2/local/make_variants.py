"""Make code variants of a patched UniDefense checkout for the cross-spoof pilot (all edits are exact-once replacements).

  V0  original FSL
  V1  DFM also masks the rim: rings l1 = 9..16 (two rings per mask) are added to the 8 released masks (12 masks)
  V2  SIM as a real spectral filter: gate g(c, w) = 1 - |E_enc - E_dec|(c, w) / max, multiplied onto the COMPLEX spectrum
      (same factor on real and imaginary part), instead of the released per-channel weights on [real; imag] stacks
  V3  DFM off (ablation)
  V5  decision block ResBlock2 (two 3x3 convs) replaced by a Fourier-operator block: learnable complex filter per
      (channel, frequency) on the 8x8 feature map (global receptive field) + 1x1 channel mixing, residual
  V4  DFM replaced by amplitude mixing: for half of the batches, the amplitude of the encoder-feature spectrum is mixed with
      another sample's amplitude (lambda ~ U(0,1) per sample), the phase and the label are kept (FACT-style, on features)

  python make_variants.py --base <patched checkout> --out <dir>
"""
import argparse
import os
import shutil


def replace_once(path, old, new):
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == 1, f"{path}: expected exactly one match for {old[:60]!r}, found {s.count(old)}"
    open(path, "w", encoding="utf-8").write(s.replace(old, new))


DISCS_OLD = """        for i in range(1, 9):
            disc = generate_disc(16, i)
            disc_list.append(disc)
"""
DISCS_NEW = DISCS_OLD + """        # rim rings l1 = 9..16, two rings per mask; the released code never masks them
        for i in range(9, 17, 2):
            disc_list.append(torch.minimum(generate_disc(16, i), generate_disc(16, i + 1)))
"""
CORR_OLD = """        style_resi = torch.abs(mid_ext_freq - mid_rec_freq)
        style_resi = torch.mean(style_resi, dim=[-2, -1])
        style_resi = torch.softmax(style_resi, dim=-1)
        style_resi = style_resi / style_resi.max()

        # larger difference, larger stylish features
        return 1. - style_resi
"""
CORR_NEW = """        diff = mid_ext_freq - mid_rec_freq                      # (N, 2C, H, W/2+1): [real; imag]
        re, im = torch.chunk(diff, 2, dim=1)
        mag = torch.sqrt(re ** 2 + im ** 2 + 1e-12)             # complex modulus per (channel, frequency)
        # larger difference, larger stylish features; one gate per (channel, frequency)
        return 1. - mag / mag.amax(dim=(1, 2, 3), keepdim=True)
"""
HEAD_OLD = """        feat_freq = self.spat2freq(feat)
        att_freq = corr.unsqueeze(-1).unsqueeze(-1) * feat_freq
        att = self.freq2spat(att_freq, size=feat.shape[-2:])
        return feat + alpha * att
"""
HEAD_NEW = """        feat_freq = torch.fft.rfft2(feat, norm=self.freq_norm)
        att = torch.fft.irfft2(corr * feat_freq, s=feat.shape[-2:], norm=self.freq_norm)
        return feat + alpha * att
"""
AMP_OLD = """            if np.random.rand() > 0.5:
                # monte-carlo frequency bands masking
                freq_mask = self.mc_mask(ext_feat3, corr, targets)
                freq_mask = freq_mask.unsqueeze(1)
                ext_freq = torch.fft.fft2(ext_feat3, norm=self.freq_norm)
                ext_freq = torch.fft.fftshift(ext_freq)
                masked_ext_freq = ext_freq * freq_mask
                masked_ext_freq = torch.fft.ifftshift(masked_ext_freq)
                masked_ext = torch.fft.ifft2(masked_ext_freq, norm=self.freq_norm).real
"""
AMP_NEW = """            if np.random.rand() > 0.5:
                # amplitude mixing: keep the phase, mix the amplitude with a shuffled partner of the batch
                ext_freq = torch.fft.fft2(ext_feat3, norm=self.freq_norm)
                amp, pha = torch.abs(ext_freq), torch.angle(ext_freq)
                lam = torch.rand(amp.shape[0], 1, 1, 1, device=amp.device)
                amp_mix = (1. - lam) * amp + lam * amp[torch.randperm(amp.shape[0], device=amp.device)]
                masked_ext = torch.fft.ifft2(torch.polar(amp_mix, pha), norm=self.freq_norm).real
"""
DFM_OLD = "            if np.random.rand() > 0.5:\n"
DFM_NEW = "            if False:  # DFM off (ablation)\n"

SPEC_CLASS = '''class SpecBlock(nn.Module):
    """Fourier-operator block (FNO / global-filter style): y = irfft2(W * rfft2(x)), W complex per (channel, frequency)."""
    def __init__(self, norm, affine, activation, depth=512, size=8):
        super().__init__()
        w = torch.zeros(depth, size, size // 2 + 1, 2)
        w[..., 0] = 1.0                                    # start as the identity filter
        self.filt = nn.Parameter(w + 0.02 * torch.randn_like(w))
        self.mix1 = nn.Conv2d(depth, depth, 1, bias=False)
        self.norm1 = norm(depth, affine=affine)
        self.act = activation(inplace=True)
        self.mix2 = nn.Conv2d(depth, depth, 1, bias=False)
        self.norm2 = norm(depth, affine=affine)

    def forward(self, x):
        f = torch.fft.rfft2(x, norm='ortho') * torch.view_as_complex(self.filt)
        y = torch.fft.irfft2(f, s=x.shape[-2:], norm='ortho')
        y = self.act(self.norm1(self.mix1(y)))
        y = self.norm2(self.mix2(y))
        return self.act(y + x)


class FSL(nn.Module):
'''
SPEC_OLD_CLS = "class FSL(nn.Module):\n"
SPEC_OLD_USE = "        self.emb_block2 = ResBlock2(mid_depth, enc_norm, affine, activation)\n"
SPEC_NEW_USE = "        self.emb_block2 = SpecBlock(enc_norm, affine, activation, 512, 8)\n"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="V0,V1,V2,V3,V4,V5", help="comma list; an existing UD_<v> folder (with its runs) is deleted when re-made")
    a = ap.parse_args()
    for v in a.only.split(","):
        dst = os.path.join(a.out, f"UD_{v}")
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(a.base, dst, ignore=shutil.ignore_patterns("runs", "__pycache__", "*.log"))
        fsl = os.path.join(dst, "model", "fsl.py")
        if v == "V1":
            replace_once(fsl, DISCS_OLD, DISCS_NEW)
        if v == "V2":
            replace_once(fsl, CORR_OLD, CORR_NEW)
            replace_once(fsl, HEAD_OLD, HEAD_NEW)
        if v == "V3":
            replace_once(fsl, DFM_OLD, DFM_NEW)
        if v == "V4":
            replace_once(fsl, AMP_OLD, AMP_NEW)
        if v in ("V5", "V6", "V7", "V8", "V9"):
            replace_once(fsl, SPEC_OLD_CLS, SPEC_CLASS)
            replace_once(fsl, SPEC_OLD_USE, SPEC_NEW_USE)
        if v == "V6":   # control: the spectral filter is frozen at the identity (block = residual 1x1 MLP)
            replace_once(fsl, "self.filt = nn.Parameter(w + 0.02 * torch.randn_like(w))", "self.filt = nn.Parameter(w, requires_grad=False)")
        if v == "V7":   # filter stored as delta around the identity, effective step x20 so that it can actually move
            replace_once(fsl, "self.filt = nn.Parameter(w + 0.02 * torch.randn_like(w))", "self.filt = nn.Parameter(0.001 * torch.randn_like(w))")
            replace_once(fsl, "* torch.view_as_complex(self.filt)", "* (1.0 + 20.0 * torch.view_as_complex(self.filt))")
        if v == "V8":   # GFNet-style: random (not identity) complex filter, effective W ~ N(0,1) (20 x 0.05), step x20
            replace_once(fsl, "self.filt = nn.Parameter(w + 0.02 * torch.randn_like(w))", "self.filt = nn.Parameter(0.05 * torch.randn_like(w))")
            replace_once(fsl, "* torch.view_as_complex(self.filt)", "* (20.0 * torch.view_as_complex(self.filt))")
        if v == "V9":   # FNO-style: keep only low modes (|ky|<=2, kx<=2), identity-delta filter with step x20
            replace_once(fsl, "self.filt = nn.Parameter(w + 0.02 * torch.randn_like(w))", "self.filt = nn.Parameter(0.001 * torch.randn_like(w)); m = torch.zeros(size, size // 2 + 1); m[[0, 1, 2, size - 2, size - 1], :3] = 1.0; self.register_buffer('keep', m)")
            replace_once(fsl, "* torch.view_as_complex(self.filt)", "* (1.0 + 20.0 * torch.view_as_complex(self.filt)) * self.keep")
        print("made", dst)
