"""
He, Chen, Xie, Li, Dollar, Girshick (2021) — "Masked Autoencoders Are Scalable Vision Learners"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple
import numpy as np


# ── Core idea ─────────────────────────────────────────────────────────────────
# Paper §1: MAE extends the masked autoencoder idea (BERT for vision).
# Three key design choices enable scalable SSL:
#   1. High masking ratio (75%) — forces holistic understanding, not patch extrapolation
#   2. Asymmetric encoder-decoder — encoder sees only visible patches (no mask tokens)
#   3. Lightweight decoder — reconstruction task in pixel space
#
# Why high masking ratio? Images have heavy spatial redundancy — low masking is
# trivially solved by extrapolating neighboring patches. 75% removes this shortcut
# and requires understanding scene semantics. Language (BERT) uses only ~15% masking
# because text is already information-dense.
#
# Why no mask tokens in encoder? Mask tokens inflate computation (encoder processes
# all N positions). Removing them from the encoder reduces cost by ~3-4x.


# ── Patch tokenization ────────────────────────────────────────────────────────
# Paper §3: divide image into non-overlapping 16×16 patches (ViT standard).
# Each patch is linearly projected to a D-dimensional token.
# Positional embeddings (sinusoidal, no learnable bias) added to all tokens.

@dataclass
class PatchConfig:
    """Paper §3: image patchification setup."""
    image_size:    int = 224   # input resolution
    patch_size:    int = 16    # paper default; ViT-L/16 uses 16×16 patches
    embed_dim:     int = 1024  # ViT-L embedding dimension

    @property
    def n_patches(self) -> int:
        """Number of patches in the image: (image_size / patch_size)²."""
        n_per_side = self.image_size // self.patch_size
        return n_per_side * n_per_side   # = 196 for 224×224 with 16×16 patches

    @property
    def patch_pixels(self) -> int:
        """Number of pixels per patch (reconstruction target size)."""
        return self.patch_size * self.patch_size * 3   # ×3 for RGB


# ── Random masking strategy ───────────────────────────────────────────────────
# Paper §3: sample patches without replacement, uniform distribution.
# Masking ratio r = 75% is the key hyperparameter (ablated in §5, Table 1d).
# No center bias (uniform) — avoids the model ignoring peripheral information.
#
# Alternative strategies tested (§5, Table 1f):
#   - block masking (contiguous regions) — worse than random
#   - grid masking (regular pattern) — worse than random
# Random masking is simplest and best.

def random_mask(
    n_patches:     int,
    masking_ratio: float = 0.75,   # paper default; ablated in §5
    rng:           np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Paper §3: sample visible and masked patch indices.
    Returns (visible_idx, masked_idx) — both are permutations of range(n_patches).
    No replacement; uniform distribution.
    """
    if rng is None:
        rng = np.random.default_rng()
    n_visible = int(n_patches * (1 - masking_ratio))
    perm      = rng.permutation(n_patches)
    visible_idx = perm[:n_visible]       # ~25% of patches
    masked_idx  = perm[n_visible:]       # ~75% of patches
    return visible_idx, masked_idx


# ── Asymmetric encoder (ViT on visible patches only) ──────────────────────────
# Paper §3: encoder is a standard ViT that processes ONLY the visible subset.
# Mask tokens are NOT added to the encoder input — they are reserved for the decoder.
# This is the key compute saving: encoder processes 25% of patches instead of 100%.
#
# After encoding, visible patch tokens are passed to the decoder along with
# mask tokens appended at the masked positions.

@dataclass
class MAEEncoder:
    """
    Paper §3: ViT encoder applied to visible patches only (no mask tokens).
    Configuration: ViT-L (1024-d, 24 blocks, 16 heads) for ablations;
    ViT-H (1280-d, 32 blocks, 16 heads) for best results.
    """
    embed_dim:    int = 1024    # ViT-L embedding dimension
    n_blocks:     int = 24      # Transformer depth
    n_heads:      int = 16
    patch_config: PatchConfig = field(default_factory=PatchConfig)

    def forward(
        self,
        tokens:      np.ndarray,   # shape (n_visible, embed_dim) — visible patch tokens
        positions:   np.ndarray,   # shape (n_visible,) — positional indices
    ) -> np.ndarray:
        """
        Produce encoded representations for visible patches.
        Positional embeddings added to preserve location information.
        Returns shape (n_visible, embed_dim).
        Pseudocode — actual Transformer blocks not computed.
        """
        _ = positions   # positional embeddings are added inside the Transformer
        return tokens   # stub: each token passes through 24 Transformer blocks


# ── Lightweight decoder ───────────────────────────────────────────────────────
# Paper §3: decoder takes full set of tokens (encoded visible + mask tokens).
# Mask token: a shared learnable vector added at each masked position.
# Positional embeddings added to all tokens in the full sequence so mask tokens
# know their location in the image.
#
# Decoder is much smaller than encoder (by design):
#   - 8 Transformer blocks (vs 24 in ViT-L encoder)
#   - 512-d (vs 1024-d in encoder)
#   - <10% of computation per token vs encoder
# Final layer: linear projection → pixel values for each masked patch.

@dataclass
class MAEDecoder:
    """
    Paper §3: lightweight Transformer decoder for pixel reconstruction.
    Only used during pre-training; discarded at fine-tuning time.
    """
    embed_dim:   int = 512    # decoder embedding dim (narrow vs encoder)
    n_blocks:    int = 8      # decoder depth (shallow vs encoder)
    n_heads:     int = 16

    def forward(
        self,
        encoded_visible:  np.ndarray,   # shape (n_visible, encoder_dim)
        mask_token:       np.ndarray,   # shape (decoder_embed_dim,) — shared learned vector
        visible_idx:      np.ndarray,   # which positions are visible
        masked_idx:       np.ndarray,   # which positions are masked
        n_patches:        int,
    ) -> np.ndarray:
        """
        Reconstruct full token sequence; output shape (n_masked, patch_pixels).
        Process:
          1. Project visible tokens to decoder dim.
          2. Insert mask tokens at masked positions with positional embeddings.
          3. Run full sequence through Transformer blocks.
          4. Apply linear head to masked positions only → pixel predictions.
        """
        n_masked    = len(masked_idx)
        patch_dim   = self.embed_dim
        # Stub: decoder produces one vector per masked patch
        return np.zeros((n_masked, patch_dim))


# ── Reconstruction target: pixel values ───────────────────────────────────────
# Paper §3: reconstruction target is pixel values of masked patches.
# Loss: mean squared error (MSE) on masked patches only (not visible ones).
# Optional: normalize pixels within each patch (mean/std) before computing MSE.
# Normalized pixel target improves results (§5, Table 1e).
#
# Key contrast with BERT: BERT predicts discrete tokens (semantic units);
# MAE predicts continuous pixel values (low-level). This is why the decoder
# design matters more in MAE — the decoder must bridge from latent repr to pixels.

def mae_reconstruction_loss(
    pred_pixels:   np.ndarray,   # shape (n_masked, patch_pixels) — model predictions
    target_pixels: np.ndarray,   # shape (n_masked, patch_pixels) — ground truth pixels
    normalize:     bool = True,  # paper §3: normalize pixels within each patch
) -> float:
    """
    MSE loss on masked patches only (paper §3).
    Loss is NOT computed on visible patches (different from classical DAE).
    """
    if normalize:
        # Normalize each patch to zero mean, unit variance (per-patch statistics)
        target_mean = target_pixels.mean(axis=1, keepdims=True)
        target_std  = target_pixels.std(axis=1, keepdims=True) + 1e-6
        target_pixels = (target_pixels - target_mean) / target_std

    return float(np.mean((pred_pixels - target_pixels) ** 2))


# ── Full MAE forward pass ──────────────────────────────────────────────────────
# Paper §3 Algorithm (pseudocode):
#   1. Patchify image → N patch tokens + positional embeddings
#   2. Randomly sample mask → visible subset (25%), masked subset (75%)
#   3. Encoder: process visible tokens only → encoded visible tokens
#   4. Append mask tokens at masked positions + positional embeddings
#   5. Decoder: process full sequence → pixel predictions for masked positions
#   6. Compute MSE on masked positions

class MAEOutput(NamedTuple):
    loss:         float
    visible_idx:  np.ndarray   # indices of unmasked patches
    masked_idx:   np.ndarray   # indices of masked patches


def mae_forward(
    image:         np.ndarray,    # shape (H, W, C) — raw input image
    patch_cfg:     PatchConfig,
    encoder:       MAEEncoder,
    decoder:       MAEDecoder,
    masking_ratio: float = 0.75,
    normalize_target: bool = True,
) -> MAEOutput:
    """
    Full MAE pre-training forward pass (paper §3, Figure 1).
    Returns loss and mask indices for logging.
    Pseudocode — actual pixel extraction and ViT forward passes stubbed.
    """
    N = patch_cfg.n_patches

    # Step 2: random masking
    visible_idx, masked_idx = random_mask(N, masking_ratio)

    # Step 3: encode visible patches only
    visible_tokens = np.random.randn(len(visible_idx), encoder.embed_dim)   # stub
    encoded        = encoder.forward(visible_tokens, visible_idx)

    # Step 4-5: decode → pixel predictions for masked patches
    mask_token  = np.zeros(decoder.embed_dim)   # learned shared mask embedding
    pred_pixels = decoder.forward(encoded, mask_token, visible_idx, masked_idx, N)

    # Step 6: compute MSE loss
    target_pixels = np.random.randn(len(masked_idx), patch_cfg.patch_pixels)   # stub
    pred_pixels_resized = np.zeros_like(target_pixels)                          # stub
    loss = mae_reconstruction_loss(pred_pixels_resized, target_pixels, normalize_target)

    return MAEOutput(loss=loss, visible_idx=visible_idx, masked_idx=masked_idx)


# ── Fine-tuning: two evaluation protocols ────────────────────────────────────
# Paper §4.1: after pre-training, evaluate representations in two ways:
#
# (A) End-to-end fine-tuning: update all parameters with labeled data.
#     - MAE pre-trained ViT-L achieves 85.9% on ImageNet (50 epochs vs 200 from scratch)
#     - ViT-H achieves 86.9% → 87.8% with extra regularization (§4.2)
#
# (B) Linear probing: train a linear classifier on frozen MAE features.
#     - 73.5% for ViT-L — lower than contrastive methods (which peak here)
#     - MAE representations are richer for fine-tuning than linear probing
#     - Key observation: "contrastive methods learn more linearly separable features"
#
# Linear probing performance being lower than expected is an interesting property:
# MAE representations appear to be more useful for downstream tasks when allowed
# to adapt (fine-tuning) than when used as fixed features.

class EvaluationResult(NamedTuple):
    method:    str
    protocol:  str        # "fine-tune" or "linear-probe"
    top1_acc:  float      # ImageNet top-1 accuracy


MAE_RESULTS: list[EvaluationResult] = [
    EvaluationResult("MAE ViT-L/16",     "fine-tune",    85.9),
    EvaluationResult("MAE ViT-H/14",     "fine-tune",    86.9),
    EvaluationResult("MAE ViT-H/14",     "fine-tune",    87.8),   # with extra augmentation
    EvaluationResult("MAE ViT-L/16",     "linear-probe", 73.5),
    EvaluationResult("DINO ViT-L/16",    "linear-probe", 78.2),   # contrastive reference
]


# ── Compute efficiency ─────────────────────────────────────────────────────────
# Paper §4.1 / §5: asymmetric design accelerates pre-training by 3× or more.
# Encoder processes only 25% of patches → 4× reduction in encoder computation.
# Overall: MAE is 3.5× faster than full-masking approach with equivalent accuracy.
# Enables training ViT-H (large model) on a single 8-GPU machine.

@dataclass
class ComputeEfficiency:
    """Paper §4.1: compute advantage of asymmetric encoder-decoder."""
    visible_fraction:  float = 0.25   # encoder processes 25% of patches
    decoder_compute_fraction: float = 0.10  # decoder is <10% of encoder per token
    overall_speedup:   float = 3.5    # measured training time speedup (§4.1)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_patch_count() -> None:
    # 224×224 image with 16×16 patches → 196 patches
    cfg = PatchConfig(image_size=224, patch_size=16)
    assert cfg.n_patches == 196
    # 75% masking → 49 visible, 147 masked
    n_visible = int(cfg.n_patches * 0.25)
    assert n_visible == 49


def test_example_random_mask_correct_sizes() -> None:
    # random_mask should return complementary index sets
    n = 196
    rng = np.random.default_rng(0)
    visible, masked = random_mask(n, masking_ratio=0.75, rng=rng)
    assert len(visible) == 49    # 25% visible
    assert len(masked)  == 147   # 75% masked
    assert len(set(visible) & set(masked)) == 0    # disjoint
    assert len(set(visible) | set(masked)) == n    # union = all patches


def test_example_mse_loss_on_masked_only() -> None:
    # Loss should be 0 when predictions match targets exactly
    n_masked, patch_dim = 147, 768   # 16×16×3
    pred    = np.ones((n_masked, patch_dim))
    target  = np.ones((n_masked, patch_dim))
    # Without normalization: MSE = 0 for perfect match
    loss = mae_reconstruction_loss(pred, target, normalize=False)
    assert abs(loss) < 1e-6


def test_example_encoder_sees_only_visible() -> None:
    # Encoder input should have n_visible tokens, not n_total
    n_total   = 196
    n_visible = 49
    cfg       = PatchConfig()
    enc       = MAEEncoder(patch_config=cfg)
    tokens    = np.random.randn(n_visible, enc.embed_dim).astype(np.float32)
    positions = np.random.choice(n_total, n_visible, replace=False)
    output    = enc.forward(tokens, positions)
    assert output.shape == (n_visible, enc.embed_dim)   # encoder output matches visible count


def test_example_compute_efficiency() -> None:
    # Encoder processes 25% of patches; overall speedup ~3.5×
    eff = ComputeEfficiency()
    assert eff.visible_fraction == 0.25
    assert eff.overall_speedup >= 3.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: actual ViT Transformer block (attention + FFN) — standard architecture;
#            MAE's contribution is the training methodology, not the block design
# uncovered: transfer learning on COCO detection / ADE20K segmentation (§4.3-4.4) —
#            evaluation results showing MAE pre-training > supervised; no new concepts
# uncovered: block masking and grid masking ablations (§5 Table 1f) — empirical
#            evidence that random uniform masking is best; represented conceptually
# uncovered: DALL-E VQ-VAE token prediction (BEiT comparison) — prior work;
#            MAE uses pixel targets instead; distinction noted in paper §2
# uncovered: normalization of visible patch targets (not normalized) — the key
#            distinction is that loss is on masked only; that design choice is covered
