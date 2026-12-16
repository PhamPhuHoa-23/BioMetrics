"""Standalone self-implemented Face Anti-Spoofing models (Seminar 2 & Final Project).

Implements the Frequency Shortcut Learning (FSL) architecture from Cao & Ma (WACV 2025)
from first principles without importing docs/UniDefense, alongside controlled ablation
and improved variants targeting three audited limitations:
  1. Inference waste: dec_block2..3 run at eval despite SIM only using dec_block1.
  2. SIM phase distortion & batch-size dependence (batch-wide max over [real; imag]).
  3. DFM high-frequency blind spot (l1=1..8 covers 142/256 bins; misses 113 corner bins)
     and heavy spatial ResBlock2 (4.7M params) vs lightweight spectral filtering.
"""
from .fsl_core import (
    FSLCore,
    FSLConfig,
    SoftMarginTripletLoss,
    build_dfm_discs,
    build_fsl_model,
    patch_frequency_loss,
)
from .fsl_variants import (
    VARIANT_REGISTRY,
    AmpMixFSL,
    ChromaLumaFSL,
    EarlyCDCFSL,
    IBNFlatFSL,
    PatchSpecFSL,
    build_fsl_variant,
)

__all__ = [
    "AmpMixFSL",
    "ChromaLumaFSL",
    "EarlyCDCFSL",
    "FSLConfig",
    "FSLCore",
    "IBNFlatFSL",
    "PatchSpecFSL",
    "SoftMarginTripletLoss",
    "VARIANT_REGISTRY",
    "build_dfm_discs",
    "build_fsl_model",
    "build_fsl_variant",
    "patch_frequency_loss",
]
