"""Frequency-band operations on image tensors (B, C, H, W), H = W = 256.

17 bands that partition the spectrum: band 0 is DC, bands 1..16 are square rings, ring r holding the bins with
8(r-1) <= max(|u|, |v|) < 8r (the Nyquist bins go to ring 16).

remove  zero a band: what Algorithm 1 and DFM of Cao and Ma (WACV 2025) do.
insert  take a band from a donor image, three ways:
  paired     the donor's complex coefficients (donor = the same picture after a codec)
  amplitude  the donor's amplitude, the picture's own phase
  energy     only the donor's band energy per channel; the pattern inside the band stays the picture's own
"""
import torch

N_BANDS = 17
RINGS = list(range(1, N_BANDS))
MODES = ("paired", "amplitude", "energy")


def band_index(size=256, device="cpu"):
    f = (torch.fft.fftfreq(size, device=device) * size).abs()
    m = torch.maximum(f[:, None], f[None, :])
    idx = torch.clamp((m // (size // 32)).long(), max=15) + 1
    idx[0, 0] = 0
    return idx


def in_bands(idx, bands):
    return torch.isin(idx, torch.as_tensor(list(bands), device=idx.device))


def remove(x, idx, bands):
    F = torch.fft.fft2(x)
    return torch.fft.ifft2(F * ~in_bands(idx, bands)).real


def band_energy(F, idx):
    """Mean squared amplitude per band: (B, C, N_BANDS)."""
    p = (F.real ** 2 + F.imag ** 2).flatten(2)
    out = torch.zeros(*p.shape[:2], N_BANDS, dtype=p.dtype, device=p.device)
    flat = idx.flatten()
    out.index_add_(2, flat, p)
    return out / torch.bincount(flat, minlength=N_BANDS).to(p.dtype)


def insert(x, donor, idx, sel, mode):
    """sel: list of bands (same for the whole batch) or a bool tensor (B, N_BANDS)."""
    F, D = torch.fft.fft2(x), torch.fft.fft2(donor)
    if not torch.is_tensor(sel):
        s = torch.zeros(len(x), N_BANDS, dtype=torch.bool, device=x.device)
        s[:, list(sel)] = True
        sel = s
    m = sel[:, idx].unsqueeze(1)
    if mode == "paired":
        G = D
    elif mode == "amplitude":
        G = torch.polar(D.abs(), F.angle())
    elif mode == "energy":
        g = torch.sqrt(band_energy(D, idx) / band_energy(F, idx).clamp_min(1e-12))
        G = F * g[:, :, idx]
    else:
        raise ValueError(mode)
    return torch.fft.ifft2(torch.where(m, G, F)).real


def band_noise(shape, idx, bands, rms, generator=None):
    """Gaussian noise confined to each of `bands`, every band scaled to the given rms (positive-control shortcut)."""
    out = torch.zeros(shape, device=idx.device)
    for b in bands:
        n = torch.randn(shape, device=idx.device, generator=generator)
        n = torch.fft.ifft2(torch.fft.fft2(n) * in_bands(idx, [b])).real
        out = out + n * (rms / n.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt())
    return out
