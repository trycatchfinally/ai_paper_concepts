"""
Ramesh et al. (2022) — "Hierarchical Text-Conditional Image Generation with CLIP Latents"
(DALL-E 2 / unCLIP)

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import Any
import numpy as np


# ── Two-stage hierarchical model ("unCLIP") ───────────────────────────────────
# §3: factorize p(x | y) = ∫ p(x | z_i, y) p(z_i | y) dz_i
#   y:   text caption (or tokens)
#   z_i: CLIP image embedding of the target image
#   x:   generated image
# The name "unCLIP" reflects reversing CLIP: CLIP maps x → z_i;
# this model maps (z_i, y) → x (the decoder) and y → z_i (the prior).
# Key insight: z_i encodes *what* is in the image; the decoder fills in *how* it looks.

@dataclass
class UnCLIPPipeline:
    """§3: two-stage generative pipeline."""
    clip_embed_dim: int = 512    # CLIP ViT-L/14 image embedding dimension
    prior_type:     str = "diffusion"   # "diffusion" or "autoregressive" (§5.1)
    decoder_params: int = 3_500_000_000  # GLIDE-based decoder, 3.5B params (§5.2)


# ── CLIP image embeddings as an intermediate ──────────────────────────────────
# §2: CLIP (Radford et al. 2021) trains a joint image-text encoder via contrastive loss.
# Image encoder: ViT-L/14 → 512-dim embedding z_i.
# Text encoder: Transformer → 512-dim embedding z_t.
# CLIP loss: maximise cosine similarity of (z_i, z_t) pairs; minimise cross-pair.
# Observation in §3: z_i captures semantics and style; z_t is more rigid.
# Benefit of using z_i as intermediate: rich visual prior, easy to vary with DDIM η.

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """CLIP training signal: cosine sim between image and text embeddings (§2)."""
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a_norm, b_norm))


# ── Prior: P(z_i | y) ────────────────────────────────────────────────────────
# §5.1: two prior variants evaluated; diffusion wins on quality/diversity trade-off.
#
# Autoregressive (AR) prior:
#   - PCA-compress z_i from 512-D to 319-D; quantize to discrete tokens.
#   - Predict with a Transformer (causal, decoder-only).
#   - Input: CLIP text tokens + text embedding z_t → predict z_i tokens.
#
# Diffusion prior (preferred):
#   - Decoder-only Transformer (not U-Net) operating on a sequence including:
#     encoded text tokens, CLIP text embedding, timestep embedding, noisy z_i.
#   - Trained to denoise z_i directly in continuous space (no quantization).
#   - Conditioned on z_t (text embedding) and full token sequence.

@dataclass
class DiffusionPrior:
    """§5.1: decoder-only Transformer that denoises CLIP image embeddings."""
    d_model: int = 512     # dimension of z_i and model hidden state
    n_layers: int = 24     # Transformer decoder layers (approximate; paper: large model)

    def sequence_context(self) -> list[str]:
        """§5.1: input sequence tokens for the diffusion prior Transformer."""
        return [
            "encoded_text_tokens",   # tokenized caption (BPE)
            "clip_text_embedding",   # z_t — final token of CLIP text encoder
            "diffusion_timestep",    # sinusoidal embedding for t
            "noisy_zi",              # z_i noised to step t (the denoising target)
        ]


@dataclass
class ARPrior:
    """§5.1: autoregressive prior over PCA-compressed, quantized CLIP embeddings."""
    n_pca_dims:    int = 319   # paper: PCA from 512 → 319 dimensions
    n_bins:        int = 1024  # quantization levels per PCA dimension (paper: 1024)

    def pca_project(self, z_i: np.ndarray, components: np.ndarray) -> np.ndarray:
        """Project 512-D CLIP embedding to n_pca_dims via top PCA components."""
        result: np.ndarray[Any, np.dtype[Any]] = z_i @ components.T   # (n_pca_dims,)
        return result

    def quantize(self, z_proj: np.ndarray) -> np.ndarray:
        """Bin continuous PCA coordinates to {0, …, n_bins-1} integer tokens."""
        # Normalize to [0, 1], then bin
        z_norm = (z_proj - z_proj.min()) / ((z_proj.max() - z_proj.min()) + 1e-8)
        result: np.ndarray[Any, np.dtype[Any]] = np.clip((z_norm * self.n_bins).astype(np.int32), 0, self.n_bins - 1)
        return result


# ── Decoder: P(x | z_i, y) ───────────────────────────────────────────────────
# §5.2: GLIDE-based diffusion decoder (3.5B params).
# Conditioned on both z_i (projected + tiled into attention layers) and
# CLIP text tokens y (classifier-free guidance).
# Architecture: GLIDE U-Net with additional cross-attention over projected z_i.
# Upsampler stack: 64×64 → 256×256 → 1024×1024 (two additional diffusion upsamplers).

@dataclass
class DiffusionDecoder:
    """§5.2: GLIDE-based decoder conditioned on CLIP image embedding z_i and text y."""
    base_resolution:  int = 64    # base generation resolution
    final_resolution: int = 1024  # after two upsampler stages

    def upsample_stages(self) -> list[tuple[int, int]]:
        """§5.2: two upsampler diffusion models applied after the base decoder."""
        return [(64, 256), (256, 1024)]   # (input_res, output_res)


# ── Image variations via DDIM η ───────────────────────────────────────────────
# §5.2 / §7.1: to generate variations of a real image:
#   1. Encode image → z_i via CLIP image encoder.
#   2. Use z_i directly as the prior output (skip prior sampling).
#   3. Sample decoder with varying η ∈ [0, 1] — DDIM stochasticity parameter.
#      η = 0: deterministic; η = 1: fully stochastic (DDPM).
# Low η preserves CLIP-level semantics; higher η adds diversity.

@dataclass
class DDIMSampler:
    """§5.2: DDIM sampling for the diffusion decoder (Song et al. 2021 ICLR)."""
    eta: float = 1.0   # η ∈ [0, 1]; 0 = deterministic, 1 = DDPM

    def step(
        self,
        x_t:      np.ndarray,   # current noisy sample
        eps_pred: np.ndarray,   # ε_θ(x_t, t)
        alpha_bar_t:  float,
        alpha_bar_tm1: float,   # ᾱ_{t-1}
    ) -> np.ndarray:
        """
        DDIM update step (Song et al. 2021 Eq. 12).
        Predicted x_0: x̂_0 = (x_t - √(1-ᾱ_t) ε_pred) / √ᾱ_t
        σ_t = η * √((1-ᾱ_{t-1})/(1-ᾱ_t)) * √(1 - ᾱ_t/ᾱ_{t-1})
        """
        x0_pred = (x_t - np.sqrt(1.0 - alpha_bar_t) * eps_pred) / np.sqrt(alpha_bar_t)
        sigma_t = (
            self.eta
            * np.sqrt((1.0 - alpha_bar_tm1) / (1.0 - alpha_bar_t))
            * np.sqrt(1.0 - alpha_bar_t / alpha_bar_tm1)
        )
        noise = np.random.randn(*x_t.shape)
        direction = np.sqrt(1.0 - alpha_bar_tm1 - sigma_t ** 2) * eps_pred
        result: np.ndarray[Any, np.dtype[Any]] = np.sqrt(alpha_bar_tm1) * x0_pred + direction + sigma_t * noise
        return result


# ── Spherical interpolation (slerp) ──────────────────────────────────────────
# §7.2 / Fig. 5: to interpolate between two CLIP image embeddings z_i^1 and z_i^2,
# use spherical linear interpolation (slerp) rather than linear interpolation.
# Slerp preserves the magnitude of the embedding; linear interpolation shrinks it.
# Decoded interpolations produce semantically smooth transitions between images.

def slerp(
    z1: np.ndarray,   # CLIP embedding of first image
    z2: np.ndarray,   # CLIP embedding of second image
    t:  float,        # interpolation parameter ∈ [0, 1]
) -> np.ndarray:
    """
    §7.2: spherical linear interpolation between two CLIP embeddings.
    slerp(z1, z2, t) = sin((1-t)Ω)/sin(Ω) * z1 + sin(tΩ)/sin(Ω) * z2
    where Ω = arccos(z1 · z2 / (|z1||z2|)).
    """
    z1_norm = z1 / (np.linalg.norm(z1) + 1e-8)
    z2_norm = z2 / (np.linalg.norm(z2) + 1e-8)
    cos_omega = np.clip(np.dot(z1_norm, z2_norm), -1.0, 1.0)
    omega = np.arccos(cos_omega)
    if np.abs(omega) < 1e-6:
        fallback: np.ndarray[Any, np.dtype[Any]] = (1.0 - t) * z1 + t * z2   # fallback for nearly identical vectors
        return fallback
    result: np.ndarray[Any, np.dtype[Any]] = (np.sin((1.0 - t) * omega) / np.sin(omega)) * z1 + \
                                             (np.sin(t * omega)          / np.sin(omega)) * z2
    return result


# ── Text diffs: CLIP embedding arithmetic ─────────────────────────────────────
# §7.3 / Fig. 7: to apply a text-described edit to an image:
#   z_d = normalize(z_t_new - z_t_old)   # direction of change in text space
# Then rotate the image embedding: z_i_new = normalize(z_i + α * z_d)
# The decoder generates images "shifted" in the direction of the text diff.
# Example: move from "happy" to "sad" — subtract "happy" embedding, add "sad" embedding.

def text_diff(
    z_t_old: np.ndarray,   # CLIP text embedding of original prompt
    z_t_new: np.ndarray,   # CLIP text embedding of target description
) -> np.ndarray:
    """§7.3: unit-norm direction of change in CLIP text embedding space."""
    diff = z_t_new - z_t_old
    norm = np.linalg.norm(diff)
    result: np.ndarray[Any, np.dtype[Any]] = diff / (norm + 1e-8)
    return result


def apply_text_diff(
    z_i:    np.ndarray,   # CLIP image embedding of source image
    z_d:    np.ndarray,   # unit text diff direction
    alpha:  float = 0.5,  # strength of the edit
) -> np.ndarray:
    """§7.3: rotate z_i in the direction of z_d; re-normalize to unit sphere."""
    z_edited = z_i + alpha * z_d
    result: np.ndarray[Any, np.dtype[Any]] = z_edited / (np.linalg.norm(z_edited) + 1e-8)
    return result


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_cosine_similarity_identical() -> None:
    # §2: identical embeddings → cosine sim = 1
    z = np.random.randn(512)
    sim = cosine_similarity(z, z)
    assert abs(sim - 1.0) < 1e-6


def test_example_slerp_endpoints() -> None:
    # §7.2: slerp at t=0 → z1; slerp at t=1 → z2 (up to scale)
    z1 = np.array([1.0, 0.0])
    z2 = np.array([0.0, 1.0])
    assert np.allclose(slerp(z1, z2, 0.0), z1, atol=1e-6)
    assert np.allclose(slerp(z1, z2, 1.0), z2, atol=1e-6)


def test_example_slerp_midpoint() -> None:
    # §7.2: midpoint of 90° arc → 45° unit vector
    z1 = np.array([1.0, 0.0])
    z2 = np.array([0.0, 1.0])
    mid = slerp(z1, z2, 0.5)
    assert np.allclose(np.linalg.norm(mid), np.linalg.norm(z1), atol=1e-6)
    assert np.allclose(mid, np.array([1.0, 1.0]) / np.sqrt(2.0), atol=1e-6)


def test_example_text_diff_unit_norm() -> None:
    # §7.3: text_diff output has unit norm
    zt_old = np.random.randn(512)
    zt_new = np.random.randn(512)
    zd = text_diff(zt_old, zt_new)
    assert abs(np.linalg.norm(zd) - 1.0) < 1e-6


def test_example_ar_prior_quantize_range() -> None:
    # §5.1: quantized bins must be in {0, …, n_bins-1}
    prior = ARPrior(n_pca_dims=319, n_bins=1024)
    z_proj = np.random.randn(319)
    bins = prior.quantize(z_proj)
    assert bins.shape == (319,)
    assert int(bins.min()) >= 0
    assert int(bins.max()) < 1024


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: classifier-free guidance (CFG) in the decoder (§5.2 / App C) — drop
#            conditioning with probability 10% during training; sample with scaled
#            guidance weight; same technique as Ho & Salimans 2022; not the paper's contribution
# uncovered: FID / CLIP-R-precision / photorealism evaluation (§6, Table 1) —
#            human preference study comparing unCLIP to DALL-E 1 and GLIDE; empirical results
# uncovered: CLIP representation analysis (§4) — visualization of PCA directions in z_i
#            space showing semantic structure; qualitative analysis, not an algorithm
# uncovered: upsampler architecture details (§5.2 App B) — ADM-style convolutional
#            upsamplers; same U-Net pattern as DDPM; redundant to model here
# uncovered: social impact / misuse discussion (§8) — content policy and watermarking;
#            not a generative model concept
