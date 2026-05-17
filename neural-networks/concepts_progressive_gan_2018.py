"""
Karras et al. (2018) — "Progressive Growing of GANs for Improved Quality, Stability, and Variation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import Any, Optional
import numpy as np


# ── Core idea: progressive growing ───────────────────────────────────────────
# §2: start with a 4×4 generator and discriminator; gradually add layers that
# double the spatial resolution.  Both networks grow in sync.
# Rationale: coarser resolutions are faster to train and more stable;
# the model learns coarse structure first, fine detail later.
# Final resolution in the paper: 1024×1024 (CelebA-HQ).

RESOLUTION_SCHEDULE: list[int] = [4, 8, 16, 32, 64, 128, 256, 512, 1024]


@dataclass
class ProgressiveGANStage:
    """§2: one resolution stage in the progressive training schedule."""
    resolution:    int    # current output resolution (square)
    n_images_seen: int    # images processed at this resolution before transition
    # Paper: train each resolution for ~800k images, transition over ~800k images


# ── Fade-in (smooth layer introduction) ──────────────────────────────────────
# §2 / Fig. 1: when adding a new resolution layer, blend the new layer's output
# with the upsampled previous layer using a blending weight α ∈ [0, 1].
# α linearly increases from 0 to 1 over the transition period.
# This prevents a sudden "shock" to the discriminator when a new layer is added.

def fade_in_blend(
    new_output:      np.ndarray,   # output from the new (higher-resolution) layer
    upsampled_prev:  np.ndarray,   # nearest-neighbour upsampled output of previous layer
    alpha:           float,        # α ∈ [0, 1]; 0 = old output, 1 = new output
) -> np.ndarray:
    """
    §2 Eq. in Fig. 1: toRGB(alpha * new + (1-alpha) * upsample(prev)).
    Both paths go through a toRGB 1×1 conv before blending.
    """
    assert 0.0 <= alpha <= 1.0
    return alpha * new_output + (1.0 - alpha) * upsampled_prev


# ── Minibatch standard deviation ─────────────────────────────────────────────
# §3: add a single extra feature map to the discriminator that reports the
# standard deviation of each feature across the minibatch.
# Purpose: penalises mode collapse — if the generator collapses, all samples
# look alike (low std), giving D a strong signal to reject them.
# Paper: compute std per spatial location per channel, average over all, append as map.

def minibatch_stddev(x: np.ndarray, group_size: int = 4) -> np.ndarray:
    """
    §3: compute minibatch std feature map and concatenate.
    x: (N, C, H, W) — feature maps in the discriminator's final block.
    Returns: (N, C+1, H, W) — original features + one std channel.
    """
    n, c, h, w = x.shape
    # split into groups; compute std across each group
    g = min(group_size, n)          # group size (≤ minibatch size)
    y = x.reshape(g, -1, c, h, w)  # (G, M, C, H, W); M = N // G
    y = y - y.mean(axis=0, keepdims=True)   # centre per group
    y = np.sqrt(np.mean(y ** 2, axis=0) + 1e-8)   # (M, C, H, W) std per group
    y = y.mean(axis=(1, 2, 3), keepdims=True)      # scalar per sample → (M, 1, 1, 1)
    y = np.tile(y, (g, 1, h, w))   # broadcast back to (N, 1, H, W)
    return np.concatenate([x, y], axis=1)   # (N, C+1, H, W)


# ── Equalized learning rate ───────────────────────────────────────────────────
# §4.1: instead of using initialisation tricks (e.g. He init) to set the effective
# learning rate, scale the weights at runtime by the He constant c = √(2 / fan_in).
# Weights are initialised from N(0, 1); divided by c during the forward pass.
# Effect: all layers effectively see the same learning rate regardless of fan-in.
# Prevents some layers from dominating the gradient signal due to different scales.

def he_constant(fan_in: int) -> float:
    """§4.1: per-layer scale factor; applied to weights at runtime, not at init."""
    return float(np.sqrt(2.0 / fan_in))


def equalized_lr_forward(
    w: np.ndarray,   # weight tensor, initialised from N(0, 1)
    x: np.ndarray,   # input feature map
    fan_in: int,
) -> np.ndarray:
    """
    §4.1: multiply weight by He constant *at runtime* (not at initialisation).
    This makes the effective scale of each layer explicit and consistent.
    """
    c = he_constant(fan_in)
    return np.tensordot(x, w * c, axes=1)   # simplified matmul stub


# ── Pixelwise feature normalization ──────────────────────────────────────────
# §4.2: in the generator, normalise each feature vector (per pixel) to unit length.
# Replaces batch normalisation; prevents escalation of signal magnitudes.
# Formula: b_{x,y} = a_{x,y} / sqrt((1/C) Σ_j a_{x,y,j}^2 + ε)
# This is a local response normalisation variant with no learned parameters.

def pixelwise_feature_norm(
    x: np.ndarray,   # (N, C, H, W) — generator feature maps
    eps: float = 1e-8,
) -> np.ndarray:
    """§4.2 Eq. (2): normalise each pixel's feature vector to unit RMS magnitude."""
    rms = np.sqrt(np.mean(x ** 2, axis=1, keepdims=True) + eps)  # (N, 1, H, W)
    result: np.ndarray[Any, np.dtype[Any]] = x / rms
    return result


# ── Sliced Wasserstein distance (SWD) ─────────────────────────────────────────
# §5 / Appendix A: evaluation metric used instead of FID or IS.
# Compares multi-scale Laplacian pyramid descriptors of real and generated images.
# Procedure:
#   1. Build Laplacian pyramid (128×128, 64×64, …, 16×16) for real and fake batches.
#   2. Extract 7×7 patches from each pyramid level.
#   3. Compute SWD between the two patch sets per level by:
#      a. Randomly project patches to 1-D via many random unit vectors.
#      b. Sort projections; SWD ≈ mean absolute difference of sorted 1-D projections.
# Advantage over FID: resolution-decomposed; identifies which scale has artefacts.

@dataclass
class SWDConfig:
    """§5 / App A: configuration for sliced Wasserstein distance evaluation."""
    n_projections: int = 512    # number of random 1-D projections per pyramid level
    patch_size:    int = 7      # size of Laplacian patches
    pyramid_levels: Optional[list[int]] = None   # e.g. [128, 64, 32, 16]

    def __post_init__(self) -> None:
        if self.pyramid_levels is None:
            self.pyramid_levels = [128, 64, 32, 16]


def sliced_wasserstein_1d(
    real_proj: np.ndarray,   # (N,) — 1-D projections of real patches
    fake_proj: np.ndarray,   # (M,) — 1-D projections of fake patches
) -> float:
    """
    Approximate 1-D Wasserstein distance via sorted projection comparison.
    App A: SWD ≈ E[|sort(real_proj) - sort(fake_proj)|].
    """
    real_sorted = np.sort(real_proj)
    fake_sorted = np.sort(fake_proj)
    # interpolate to the same length if N ≠ M
    n = min(len(real_sorted), len(fake_sorted))
    return float(np.mean(np.abs(real_sorted[:n] - fake_sorted[:n])))


# ── Generator and discriminator architecture sketch ───────────────────────────
# §2 / Table 2: symmetric architecture.
# Generator: latent z → 4×4 fully connected → series of conv blocks, each doubling res.
# Discriminator: mirror image — downsample, ending with 4×4 → linear → real/fake.
# Both use leaky ReLU (α=0.2) activations throughout; no batch norm in discriminator.

@dataclass
class ConvBlock:
    """§2 / Table 2: one resolution stage block (generator or discriminator)."""
    in_channels:  int
    out_channels: int
    resolution:   int    # spatial resolution this block operates at

    def n_params(self) -> int:
        """Approximate parameter count: two 3×3 conv layers."""
        return 2 * (3 * 3 * self.in_channels * self.out_channels + self.out_channels)


@dataclass
class ProgressiveGAN:
    """§2: full progressive growing GAN configuration."""
    max_resolution: int = 1024
    latent_dim:     int = 512    # paper: 512-dimensional latent z ~ N(0, I)
    channel_schedule: Optional[dict[int, int]] = None   # resolution → n_channels

    def __post_init__(self) -> None:
        if self.channel_schedule is None:
            # paper Table 2: channel counts (symmetric for G and D)
            self.channel_schedule = {
                4:    512,
                8:    512,
                16:   512,
                32:   512,
                64:   256,
                128:  128,
                256:   64,
                512:   32,
                1024:  16,
            }


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_fade_in_alpha_zero() -> None:
    # §2: α=0 → output equals upsampled previous layer (new layer has no effect)
    new  = np.ones((1, 3, 8, 8))
    prev = np.zeros((1, 3, 8, 8))
    out  = fade_in_blend(new, prev, alpha=0.0)
    assert np.allclose(out, 0.0)


def test_example_fade_in_alpha_one() -> None:
    # §2: α=1 → output equals new layer (transition complete)
    new  = np.ones((1, 3, 8, 8))
    prev = np.zeros((1, 3, 8, 8))
    out  = fade_in_blend(new, prev, alpha=1.0)
    assert np.allclose(out, 1.0)


def test_example_minibatch_stddev_shape() -> None:
    # §3: minibatch stddev adds one feature channel
    x   = np.random.randn(4, 16, 4, 4)
    out = minibatch_stddev(x, group_size=4)
    assert out.shape == (4, 17, 4, 4)   # C+1 channels


def test_example_pixelwise_feature_norm() -> None:
    # §4.2: each pixel's feature vector has RMS = 1 after normalisation
    x   = np.random.randn(2, 32, 8, 8)
    out = pixelwise_feature_norm(x)
    rms = np.sqrt(np.mean(out ** 2, axis=1))   # (2, 8, 8)
    assert np.allclose(rms, 1.0, atol=1e-6)


def test_example_sliced_wasserstein() -> None:
    # App A: SWD between identical distributions should be ~0
    samples = np.random.randn(1000)
    swd = sliced_wasserstein_1d(samples, samples)
    assert abs(swd) < 1e-9


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: CelebA-HQ dataset construction (§5 / App B) — preprocessing pipeline
#            to produce 1024×1024 aligned face images from CelebA; data engineering,
#            not generative model architecture
# uncovered: FID and MS-SSIM comparisons (§5, Table 1) — benchmark numbers showing
#            progressive training outperforms baselines; empirical results, not concepts
# uncovered: WGAN-GP loss (§4 footnote) — paper uses it but it is the Gulrajani et al.
#            contribution; modelled separately in that paper
# uncovered: training hyperparameters — Adam β1=0, β2=0.99, ε=1e-8 (§4.3) —
#            configuration details, not structural concepts
# uncovered: input latent normalisation (§4.2 note) — normalize z to unit sphere before
#            the first layer; brief mention, not a core contribution
