"""Unit tests verifying FSLCore parity, inference pruning, SIM invariance, and DFM coverage."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from seminar2.eval.metrics import measure_model_cost
from seminar2.models.fsl_core import (
    FSLConfig,
    FSLCore,
    SoftMarginTripletLoss,
    build_dfm_discs,
    build_fsl_model,
)


def test_dfm_disc_coverage_official_vs_full_12():
    d8 = build_dfm_discs(16, mode="official_8")
    assert d8.shape == (8, 16, 16)
    covered8 = int((d8.min(dim=0).values == 0.0).sum().item())
    assert covered8 == 142  # Audited coverage: 142/256 bins
    assert float(d8[:, 8, 8].min().item()) == 1.0  # DC never masked

    d12 = build_dfm_discs(16, mode="full_12")
    assert d12.shape == (12, 16, 16)
    covered12 = int((d12.min(dim=0).values == 0.0).sum().item())
    assert covered12 == 255  # Every non-DC bin covered (256 - 1 DC)
    assert float(d12[:, 8, 8].min().item()) == 1.0  # DC still preserved


def test_inference_decoder_pruning_zero_logit_diff_and_lower_flops():
    torch.manual_seed(0)
    full = build_fsl_model("fsl_core").eval()
    pruned = build_fsl_model("fsl_core_pruned").eval()
    pruned.load_state_dict(full.state_dict())

    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        y_full = full(x)["cls_out"]
        y_pruned = pruned(x)["cls_out"]
    assert torch.equal(y_full, y_pruned)

    c_full = measure_model_cost(full, input_shape=(1, 3, 256, 256), warmup=1, runs=2, device="cpu")
    c_pruned = measure_model_cost(pruned, input_shape=(1, 3, 256, 256), warmup=1, runs=2, device="cpu")
    reduction = (c_full["flops"] - c_pruned["flops"]) / c_full["flops"]
    assert reduction > 0.15, f"Expected >15% FLOPs reduction, got {reduction:.3f}"


def test_improved_sim_is_batch_size_invariant():
    torch.manual_seed(7)
    improved = build_fsl_model("fsl_improved").eval()
    x4 = torch.randn(4, 3, 256, 256)
    with torch.no_grad():
        out_batch = improved(x4)["cls_out"]
        out_single = improved(x4[:1])["cls_out"]
    assert torch.allclose(out_batch[:1], out_single, atol=1e-5)


def test_training_step_and_efficiency_for_core_and_improved():
    torch.manual_seed(42)
    x = torch.randn(4, 3, 256, 256)
    y = torch.tensor([0, 0, 1, 1], dtype=torch.long)

    for variant in ("fsl_core", "fsl_improved", "fsl_ablation_base", "fsl_no_dfm", "fsl_v5_spec8"):
        model = build_fsl_model(variant).train()
        model.cfg.dfm_prob = 1.0 if model.cfg.dfm_mode != "off" else 0.0
        triplet = SoftMarginTripletLoss(mode=model.cfg.triplet_mode)
        out = model(x, targets=y)
        logits = out["cls_out"]
        ld = out["loss_dict"]
        total = torch.nn.functional.cross_entropy(logits, y)
        if ld.get("freq") is not None:
            total = total + ld["freq"].mean()
        if ld.get("triplet_feat") is not None:
            total = total + 0.1 * triplet(ld["triplet_feat"], y)
        assert torch.isfinite(total).item()
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    c_core = measure_model_cost(build_fsl_model("fsl_core"), warmup=1, runs=2, device="cpu")
    c_imp = measure_model_cost(build_fsl_model("fsl_improved"), warmup=1, runs=2, device="cpu")
    assert c_imp["params"] < c_core["params"]
    assert c_imp["flops"] < c_core["flops"]


def test_exact_logit_parity_with_official_unidefense_fsl():
    ud_root = REPO_ROOT / "docs/UniDefense"
    if not (ud_root / "model/fsl.py").exists():
        pytest.skip("docs/UniDefense submodule not checked out")
    pytest.importorskip("timm")

    sys.path.insert(0, str(ud_root))
    from model.fsl import FSL as OfficialFSL  # type: ignore

    torch.manual_seed(123)
    off = OfficialFSL(num_classes=2, mid_depth=256, drop_rate=0.5, freq_norm="ortho", patch_size=16, mc_steps=3).eval()
    # Official FSL accidentally passes mid_depth=256 as ResBlock2(bias=...); zero those conv biases for clean parity check
    for m in off.emb_block2.modules():
        if isinstance(m, torch.nn.Conv2d) and m.bias is not None:
            torch.nn.init.zeros_(m.bias)

    ours = build_fsl_model("fsl_core").eval()

    # Map every official parameter/buffer verbatim into standalone FSLCore
    off_sd = off.state_dict()
    mapped = {}
    for k, v in off_sd.items():
        if k.startswith("extractor."):
            mapped[k[len("extractor.") :]] = v
        elif k.startswith("dec_block1."):
            mapped["dec_block1.net." + k[len("dec_block1.") :]] = v
        elif k.startswith("dec_block2."):
            mapped["dec_block2.net." + k[len("dec_block2.") :]] = v
        elif k.startswith("dec_block3."):
            mapped["dec_block3.net." + k[len("dec_block3.") :]] = v
        elif k.startswith("emb_block1.downsample."):
            mapped["emb_block1.skip." + k[len("emb_block1.downsample.") :]] = v
        elif k.startswith("emb_block2.") and k.endswith(".bias") and (".conv1." in k or ".conv2." in k):
            continue  # zeroed unintended bias in official ResBlock2
        elif k.startswith("classifier.fc."):
            mapped["classifier." + k[len("classifier.fc.") :]] = v
        else:
            mapped[k] = v

    missing, unexpected = ours.load_state_dict(mapped, strict=False)
    assert missing == [], f"Missing keys in FSLCore parity load: {missing}"
    assert unexpected == [], f"Unexpected keys in FSLCore parity load: {unexpected}"

    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        y_off = off(x)["cls_out"]
        y_ours = ours(x)["cls_out"]
    max_diff = float((y_off - y_ours).abs().max().item())
    assert max_diff < 1e-5, f"Logit mismatch vs official UniDefense FSL: max_abs_diff={max_diff}"


@pytest.mark.parametrize("variant", ["fsl_chroma", "fsl_ampmix", "fsl_cdc", "fsl_ibn_sam", "fsl_patchspec"])
def test_method_hunt_variants_batch_invariant_and_trainable(variant: str):
    from seminar2.models import build_fsl_variant

    torch.manual_seed(7)
    m = build_fsl_variant(variant).eval()
    x1 = torch.randn(1, 3, 256, 256)
    x_other = torch.randn(3, 3, 256, 256)
    with torch.no_grad():
        y_single = m(x1)["cls_out"]
        y_batch = m(torch.cat([x1, x_other], dim=0))["cls_out"][:1]
    assert torch.allclose(y_single, y_batch, atol=1e-4), f"{variant} is not batch-size invariant!"

    m.train()
    x = torch.randn(4, 3, 256, 256)
    y = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    out = m(x, targets=y)
    loss = torch.nn.functional.cross_entropy(out["cls_out"], y)
    if out["loss_dict"].get("freq") is not None:
        loss = loss + out["loss_dict"]["freq"].mean()
    if out["loss_dict"].get("aux") is not None:
        loss = loss + out["loss_dict"]["aux"]
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 10 and all(torch.isfinite(g).all() for g in grads)
