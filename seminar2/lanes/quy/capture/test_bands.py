"""Checks with a known answer, random tensors only (no data, no model).  python test_bands.py"""
import torch

import bands as B

torch.manual_seed(0)
idx = B.band_index(256)
x, d = torch.randn(4, 3, 256, 256), 2 * torch.randn(4, 3, 256, 256)

assert sorted(idx.unique().tolist()) == list(range(17)) and (idx == 0).sum() == 1
assert torch.equal(idx[1:], idx[1:].flip(0)) and torch.equal(idx[:, 1:], idx[:, 1:].flip(1))      # real output
assert torch.allclose(sum(x - B.remove(x, idx, [b]) for b in range(17)), x, atol=1e-4)            # partition
for m in B.MODES:
    assert torch.allclose(B.insert(x, x, idx, range(17), m), x, atol=1e-4), m                      # own donor = identity
    assert torch.allclose(B.insert(x, d, idx, [], m), x, atol=1e-4), m                             # nothing selected
    y = B.insert(x, d, idx, [5], m)
    assert torch.allclose(B.remove(y, idx, [5]), B.remove(x, idx, [5]), atol=1e-4), m              # other bands untouched
    e = B.band_energy(torch.fft.fft2(y), idx)[..., 5] / B.band_energy(torch.fft.fft2(d), idx)[..., 5]
    assert torch.allclose(e, torch.ones_like(e), atol=1e-3), m                                     # band 5 has the donor's energy
assert torch.allclose(B.insert(x, d, idx, range(17), "paired"), d, atol=1e-4)
sel = torch.zeros(4, 17, dtype=torch.bool)
sel[1, 3] = True
y = B.insert(x, d, idx, sel, "energy")
assert torch.allclose(y[[0, 2, 3]], x[[0, 2, 3]], atol=1e-4) and not torch.allclose(y[1], x[1], atol=1e-2)   # per image
n = B.band_noise((2, 3, 256, 256), idx, [4, 10], 0.03)
assert abs(B.remove(n, idx, [4, 10])).max() < 1e-5
assert torch.allclose(B.remove(n, idx, [4]).pow(2).mean((1, 2, 3)).sqrt(), torch.full((2,), 0.03), atol=1e-4)
print("all band checks pass")
