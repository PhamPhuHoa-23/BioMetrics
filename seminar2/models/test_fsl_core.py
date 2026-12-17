"""Unit tests verifying FSLCore parity, inference pruning, SIM invariance, and DFM coverage."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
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


# ---------------------------------------------------------------------------
# Training-step parity with docs/UniDefense (frequency loss, triplet loss, DFM, grads)
# ---------------------------------------------------------------------------


def _paired_official_and_core(seed: int = 123):
    """Return (official FSL, FSLCore) holding identical weights, or skip if the submodule is absent."""
    ud_root = REPO_ROOT / "docs/UniDefense"
    if not (ud_root / "model/fsl.py").exists():
        pytest.skip("docs/UniDefense submodule not checked out")
    pytest.importorskip("timm")
    if str(ud_root) not in sys.path:
        sys.path.insert(0, str(ud_root))
    from loss.triplet_loss import OriginalTripletLoss  # type: ignore
    from model.fsl import FSL as OfficialFSL  # type: ignore

    torch.manual_seed(seed)
    off = OfficialFSL(num_classes=2, mid_depth=256, drop_rate=0.5, freq_norm="ortho", patch_size=16, mc_steps=3)
    # Known gap (see eval-parity test): official ResBlock2 receives mid_depth=256 as `bias`, so its
    # convs carry a bias that FSLCore does not have. Zero them so both graphs are the same function.
    for m in off.emb_block2.modules():
        if isinstance(m, torch.nn.Conv2d) and m.bias is not None:
            torch.nn.init.zeros_(m.bias)
    ours = build_fsl_model("fsl_core")
    mapped = {}
    for k, v in off.state_dict().items():
        if k.startswith("extractor."):
            mapped[k[len("extractor."):]] = v
        elif k.startswith(("dec_block1.", "dec_block2.", "dec_block3.")):
            head, rest = k.split(".", 1)
            mapped[f"{head}.net.{rest}"] = v
        elif k.startswith("emb_block1.downsample."):
            mapped["emb_block1.skip." + k[len("emb_block1.downsample."):]] = v
        elif k.startswith("emb_block2.") and k.endswith(".bias") and (".conv1." in k or ".conv2." in k):
            continue
        elif k.startswith("classifier.fc."):
            mapped["classifier." + k[len("classifier.fc."):]] = v
        else:
            mapped[k] = v
    missing, unexpected = ours.load_state_dict(mapped, strict=False)
    assert missing == [] and unexpected == []
    # Dropout (p=0.5) draws from the torch RNG in a different order across the two graphs when
    # DFM runs its K pseudo-forwards; switch it off so the comparison is deterministic.
    off.dropout.p = 0.0
    ours.dropout.p = 0.0
    return off.train(), ours.train(), OriginalTripletLoss()


def _official_engine_loss(out, tgt, n_real, n_fake, triplet_fn, lambda_triplet=0.1, lambda_lf=1.0):
    """Exact copy of AbstractEngine.train_fsl_model loss assembly (engine/abstract_engine.py L383-415)."""
    ld = out["loss_dict"]
    tri = sum(triplet_fn(f, tgt) for f in ld["triplet"])
    real_lf = torch.mean(ld["freq"].narrow(0, 0, n_real))
    fake_lf = torch.mean(ld["freq"].narrow(0, n_real, n_fake))
    ce = torch.nn.functional.cross_entropy(out["cls_out"], tgt)
    return ce + lambda_triplet * tri + lambda_lf * real_lf + lambda_lf * fake_lf, ce, tri, real_lf + fake_lf


def _core_loss(out, tgt, n_real, triplet_fn, lambda_triplet=0.1, lambda_lf=1.0):
    """Loss assembly used by seminar2/train_synthaspoof.py for kind == 'fsl_core'."""
    ld = out["loss_dict"]
    lf = ld["freq"][:n_real].mean() + ld["freq"][n_real:].mean()
    tri = triplet_fn(ld["triplet_feat"], tgt)
    ce = torch.nn.functional.cross_entropy(out["cls_out"], tgt)
    return ce + lambda_lf * lf + lambda_triplet * tri, ce, tri, lf


@pytest.mark.parametrize("dfm_on", [False, True], ids=["dfm_off", "dfm_fixed_mask"])
def test_training_step_parity_with_official_unidefense(monkeypatch, dfm_on: bool):
    """One training forward/backward of FSLCore vs official UniDefense FSL on the same weights and batch.

    Compared (all must agree to float32 round-off):
      * per-sample patch frequency reconstruction loss  loss_dict["freq"]  (N,)
      * triplet embedding ext_feat3.mean(H, W) and the OriginalTripletLoss value
        (official `ori_triplet`, the one train_fsl_model uses) vs SoftMarginTripletLoss("official")
      * classification logits in train mode, with DFM either skipped or forced on
      * total loss assembled exactly as AbstractEngine.train_fsl_model, and the gradients of a
        few parameters spread over encoder, decoder, SIM and head.

    How randomness is pinned:
      * DFM gate: official runs DFM when np.random.rand() > 0.5, FSLCore when rand() < dfm_prob.
        np.random.rand is monkeypatched to 0.25 with dfm_prob = 0.0 (both skip DFM) or to 0.75 with
        dfm_prob = 1.0 (both run DFM), so the two graphs take the same branch.
      * DFM candidate masks: np.random.seed(0) right before each forward, so both draw the same
        np.random.choice(8, 3) candidates; the argmax mask choice is then a deterministic function
        of the (identical) candidate losses.
      * Dropout: set to p=0 on both (see helper); BatchNorm uses batch statistics in train mode.

    Gaps that this test does NOT cover (documented, not hidden):
      * The official ResBlock2 conv bias (bias=mid_depth bug) is zeroed for the comparison; a
        checkpoint trained with the official code has non-zero biases there that FSLCore cannot load.
      * Dropout masks are not compared (p=0), so the stochastic part of the head is out of scope.
      * The official DFM switches the whole model to train() after its pseudo-forwards, FSLCore
        restores the previous mode; identical here because both start in train mode.
      * The 'aw_triplet' (asymmetric weighted) loss is built by the engine but not used for FSL.
    """
    off, ours, ori_triplet = _paired_official_and_core()
    core_triplet = SoftMarginTripletLoss(mode="official")
    ours.cfg.dfm_prob = 1.0 if dfm_on else 0.0
    gate = 0.75 if dfm_on else 0.25  # official: DFM iff gate > 0.5; FSLCore: DFM iff gate < dfm_prob
    monkeypatch.setattr(np.random, "rand", lambda *a, **k: gate)

    torch.manual_seed(5)
    n_real, n_fake = 3, 3
    x = torch.rand(n_real + n_fake, 3, 256, 256) * 2.0 - 1.0  # model input range [-1, 1]
    tgt = torch.tensor([0] * n_real + [1] * n_fake, dtype=torch.long)

    np.random.seed(0)
    out_off = off(x, sum_real=n_real, sum_fake=n_fake)
    np.random.seed(0)
    out_ours = ours(x, targets=tgt)

    # 1. frequency reconstruction loss, per sample
    f_off = out_off["loss_dict"]["freq"]
    f_ours = out_ours["loss_dict"]["freq"]
    assert f_off.shape == f_ours.shape == (n_real + n_fake,)
    assert torch.allclose(f_off, f_ours, rtol=1e-5, atol=1e-6), (f_off - f_ours).abs().max()

    # 2. triplet embedding and loss
    e_off = out_off["loss_dict"]["triplet"][0]
    e_ours = out_ours["loss_dict"]["triplet_feat"]
    assert torch.allclose(e_off, e_ours, rtol=1e-5, atol=1e-6)
    t_off = ori_triplet(e_off, tgt)
    t_ours = core_triplet(e_ours, tgt)
    assert torch.allclose(t_off, t_ours, rtol=1e-4, atol=1e-5), (float(t_off), float(t_ours))

    # 3. train-mode logits (with or without the selected DFM mask)
    assert torch.allclose(out_off["cls_out"], out_ours["cls_out"], rtol=1e-4, atol=1e-5), (
        (out_off["cls_out"] - out_ours["cls_out"]).abs().max()
    )
    assert int(off.cur_step.item()) == int(ours.cur_step.item()) == 1

    # 4. total loss and gradients
    tot_off, *_ = _official_engine_loss(out_off, tgt, n_real, n_fake, ori_triplet)
    tot_ours, *_ = _core_loss(out_ours, tgt, n_real, core_triplet)
    assert torch.allclose(tot_off, tot_ours, rtol=1e-4, atol=1e-5), (float(tot_off), float(tot_ours))
    tot_off.backward()
    tot_ours.backward()
    pairs = {
        "extractor.conv1.weight": "conv1.weight",
        "extractor.layer3.1.conv2.weight": "layer3.1.conv2.weight",
        "dec_block1.0.weight": "dec_block1.net.0.weight",
        "dec_block3.9.weight": "dec_block3.net.9.weight",
        "theta.0.weight": "theta.0.weight",
        "emb_block1.conv1.weight": "emb_block1.conv1.weight",
        "classifier.fc.weight": "classifier.weight",
    }
    p_off = dict(off.named_parameters())
    p_ours = dict(ours.named_parameters())
    for ko, kc in pairs.items():
        g_o, g_c = p_off[ko].grad, p_ours[kc].grad
        if g_o is None or g_c is None:
            # theta/phi see only detached inputs and their output only reaches the loss through SIM
            assert g_o is None and g_c is None, ko
            continue
        scale = float(g_o.abs().max().clamp(min=1e-12))
        rel = float((g_o - g_c).abs().max()) / scale
        assert rel < 1e-3, f"grad mismatch on {ko}: rel={rel:.2e}"
