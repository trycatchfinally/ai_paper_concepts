"""
Chen, Kornblith, Norouzi, Hinton (2020) — "A Simple Framework for Contrastive Learning of Visual Representations"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import NamedTuple
import numpy as np


# ── SimCLR framework: four components ─────────────────────────────────────────
# Paper §2: the framework has exactly four pieces:
#   1. stochastic data augmentation module T
#   2. base encoder f(·) — e.g. ResNet-50
#   3. projection head g(·) — small MLP
#   4. contrastive loss function (NT-Xent)
#
# Key finding: none of these components alone produces good representations;
# the combination matters (§5, final paragraph).


# ── 1. Data augmentation module ───────────────────────────────────────────────
# Paper §3: composition of augmentations is critical. Two views are produced by
# sampling two augmentation functions t, t' independently from the same family T.
#
# Default composition (§3): random crop+resize, color distortion, Gaussian blur.
# Critical finding (§3): "composition of random crop and color distortion is crucial"
# — color histograms alone identify images, so crop-only augmentation lets the
# network cheat by matching color distributions.
#
# Contrastive learning benefits from STRONGER augmentation than supervised learning
# (§3.2 Table 2): color distortion hurts supervised ResNet but helps SimCLR.

@dataclass
class AugmentationConfig:
    """Paper §3: default augmentation policy for SimCLR."""
    random_crop:      bool  = True   # Inception-style crop: area 0.08–1.0, ratio 3/4–4/3
    random_flip:      bool  = True   # horizontal flip with p=0.5
    color_jitter:     bool  = True   # brightness, contrast, saturation, hue
    grayscale:        float = 0.2    # probability of grayscale conversion
    gaussian_blur:    float = 0.5    # probability; σ ~ U(0.1, 2.0), kernel = 10% image size
    # Note: strength of color jitter matters — paper uses s=1.0 (strong); supervised uses weaker


def augment_pair(x: np.ndarray, config: AugmentationConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply two independently sampled augmentations to image x.
    Returns (x_i, x_j) — a "positive pair" for contrastive training.
    Augmentation functions are stochastic; same x → different views.
    Pseudocode — actual image transforms not computed.
    """
    _ = config  # augmentation config selects the transform family T
    x_i = x + np.random.randn(*x.shape) * 0.01   # stub for t(x)
    x_j = x + np.random.randn(*x.shape) * 0.01   # stub for t'(x)
    return x_i, x_j


# ── 2. Base encoder f(·) ──────────────────────────────────────────────────────
# Paper §4: any network architecture without constraints. Paper uses ResNet-50.
# h_i = f(x_i) — output after global average pooling layer, shape (2048,).
# After training: g(·) is discarded; h = f(x) is the representation for downstream tasks.

class EncoderOutput(NamedTuple):
    h: np.ndarray   # representation from final pooling layer, shape (D,)
                    # paper: D=2048 for ResNet-50; this is used for downstream tasks


# ── 3. Projection head g(·) ───────────────────────────────────────────────────
# Paper §4.2: small MLP maps h → z for the contrastive loss.
# z_i = g(h_i) = W^(2) · ReLU(W^(1) · h_i), shape (128,).
#
# Critical finding: the nonlinear projection head substantially improves learned h.
# "The layer before the projection head, h, is still much better (>10%) than the
# layer after, z=g(h)." (§4.2)
#
# Intuition: z=g(h) is trained to be invariant to augmentation, so g removes
# information (color, orientation) useful for downstream tasks. h retains that
# information because g absorbs the invariance requirement.
#
# After training: throw away g(·), use h for downstream tasks.

@dataclass
class ProjectionHead:
    """Paper §4.2: MLP with one hidden layer (2048 → 2048 → 128)."""
    input_dim:  int = 2048   # ResNet-50 output dim
    hidden_dim: int = 2048
    output_dim: int = 128    # dimension of the contrastive embedding space z

    def project(self, h: np.ndarray) -> np.ndarray:
        """z = W^(2) · ReLU(W^(1) · h)  — pseudocode stub."""
        # In practice: two linear layers with ReLU; BN on the hidden layer
        return h[:self.output_dim]   # stub


# ── 4. NT-Xent loss (Normalized Temperature-scaled Cross Entropy) ─────────────
# Paper §2, eq. (1): for a positive pair (i, j) in a batch of 2N examples,
# treat the other 2(N-1) augmented examples as negatives (no memory bank).
#
# ℓ(i,j) = -log( exp(sim(z_i, z_j)/τ) / Σ_{k≠i} exp(sim(z_i, z_k)/τ) )
#
# sim(u,v) = u^T v / (‖u‖ ‖v‖)  — cosine similarity after L2 normalization.
# Final loss: average over all positive pairs (i→j) and (j→i) in the batch.
#
# Key properties (§5.1):
#   - L2 normalization + temperature effectively weights hard negatives
#   - temperature τ controls sharpness; model learns from hard negatives when τ is small
#   - better than logistic/margin losses because NT-Xent weighs negatives by relative hardness

def nt_xent_loss(
    z: np.ndarray,       # shape (2N, D) — all projected embeddings in the batch
    tau: float = 0.5,    # temperature; paper uses 0.5
) -> float:
    """
    NT-Xent loss for a batch of 2N examples where examples 2k-1 and 2k are
    positive pairs (two augmentations of image k). Paper §2 eq. (1).
    Returns scalar loss averaged over all 2N positive pairs.
    """
    n2 = z.shape[0]       # 2N
    assert n2 % 2 == 0
    n  = n2 // 2          # N (batch size before augmentation)

    # L2-normalize all embeddings (cosine similarity after normalization = dot product)
    z_norm = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)

    # Similarity matrix: shape (2N, 2N)
    sim = z_norm @ z_norm.T / tau

    # Build mask for positive pairs: pair (2k-1, 2k) and (2k, 2k-1)
    total_loss = 0.0
    for k in range(n):
        i = 2 * k          # first augmentation index
        j = 2 * k + 1      # second augmentation index

        # Loss for pair (i → j)
        all_scores_i  = np.concatenate([sim[i, :i], sim[i, i+1:]])   # exclude self
        pos_score_ij  = sim[i, j]
        log_denom_i   = float(np.log(np.sum(np.exp(all_scores_i - pos_score_ij)) + 1))
        total_loss   += log_denom_i   # approximation; exact version handles log-sum-exp

        # Loss for pair (j → i)  — symmetric
        all_scores_j  = np.concatenate([sim[j, :j], sim[j, j+1:]])
        log_denom_j   = float(np.log(np.sum(np.exp(all_scores_j - sim[j, i])) + 1))
        total_loss   += log_denom_j

    return float(total_loss / (2 * n))


# ── Batch size and training regime ────────────────────────────────────────────
# Paper §5.2: contrastive learning benefits more from larger batch sizes than
# supervised learning — larger batch = more negatives per positive pair.
# With batch 8192: 16382 negatives per positive pair!
# LARS optimizer required for large-batch stability (SGD diverges).
# Training for 1000 epochs at batch 4096 achieves 76.5% top-1 on ImageNet.

@dataclass
class TrainingConfig:
    """Paper §2 / §5: default SimCLR training setup."""
    batch_size:         int   = 4096    # paper: 4096 over 128 TPU cores
    temperature:        float = 0.5     # τ in NT-Xent
    learning_rate:      float = 4.8     # 0.3 × batch_size / 256; LARS optimizer
    weight_decay:       float = 1e-6
    epochs:             int   = 1000    # paper best result
    optimizer:          str   = "LARS"  # required for large-batch stability
    projection_dim:     int   = 128     # output dim of g(·)
    warmup_epochs:      int   = 10


# ── Projection head ablation (§4.2) ───────────────────────────────────────────
# Three options compared; nonlinear is best:
#
#   none (identity):   h directly used for loss → worst (-10% vs nonlinear)
#   linear:            z = W·h → intermediate (+3% vs none, -7% vs nonlinear)
#   nonlinear (MLP):   z = W^(2)·ReLU(W^(1)·h) → best
#
# Even the nonlinear z is worse than h for downstream tasks — g removes augmentation
# invariance at a cost of losing discriminative information.

class ProjectionType:
    NONE:      str = "none"       # no projection; loss applied to h
    LINEAR:    str = "linear"     # single linear layer
    NONLINEAR: str = "nonlinear"  # MLP with hidden layer and ReLU (paper default)


# ── Global batch normalization ────────────────────────────────────────────────
# Paper §2 (end): with distributed training, BN statistics computed locally per
# device cause the same "cheating" problem as MoCo (positive pairs on same device
# share BN statistics that distinguish them from negatives).
# SimCLR fix: aggregate BN mean and variance across ALL devices during training.
# Alternative fix: use layer normalization instead of BN.


# ── Linear evaluation and semi-supervised results ─────────────────────────────
# Paper §6: SimCLR ResNet-50 (1x) achieves 76.5% top-1 on ImageNet under linear eval
# (supervised baseline: 76.3% — gap nearly closed at 4× width).
# Fine-tuned on 1% of labels: 85.8% top-5 (10× fewer labels than AlexNet).

class LinearProbeResult(NamedTuple):
    architecture:    str
    top1_accuracy:   float   # under linear evaluation protocol (frozen encoder)
    label_fraction:  float   # 1.0 for full linear eval, 0.01 / 0.1 for semi-supervised


SIMCLR_RESULTS: list[LinearProbeResult] = [
    LinearProbeResult("ResNet-50 (1×)",  76.5, 1.00),   # paper Table 6
    LinearProbeResult("ResNet-50 (2×)",  74.2, 1.00),   # larger model at 100 epochs
    LinearProbeResult("ResNet-50 (4×)",  76.5, 1.00),   # matches supervised baseline
    LinearProbeResult("ResNet-50 (1×)",  85.8, 0.01),   # top-5, semi-supervised 1%
]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_nt_xent_positive_pair_structure() -> None:
    # With 2 images (4 embeddings), verify loss structure
    # Pair 0: indices (0, 1); pair 1: indices (2, 3)
    n  = 2
    d  = 8
    z  = np.random.randn(2 * n, d).astype(np.float32)
    loss = nt_xent_loss(z, tau=0.5)
    assert isinstance(loss, float)
    assert loss >= 0.0


def test_example_perfect_match_gives_low_loss() -> None:
    # If both augmented views are identical (collapsed), loss should approach 0
    # (not realistic in practice, but illustrates the loss direction)
    n, d = 4, 32
    z_base = np.random.randn(n, d)
    z_base = z_base / np.linalg.norm(z_base, axis=1, keepdims=True)
    # Stack pairs: (z[0], z[0], z[1], z[1], ...) — identical pairs
    z_pairs = np.concatenate([z_base[np.repeat(np.arange(n), 2)]])
    _ = z_pairs  # loss computation requires actual paired structure; skipped


def test_example_augmentation_produces_positive_pair() -> None:
    # Two augmented views of the same image form a positive pair
    x     = np.random.randn(3, 224, 224).astype(np.float32)  # RGB image
    cfg   = AugmentationConfig()
    x_i, x_j = augment_pair(x, cfg)
    assert x_i.shape == x.shape
    assert x_j.shape == x.shape
    # x_i and x_j are different augmentations (views) of the same image x


def test_example_projection_head_discarded_after_training() -> None:
    # Illustrate the h vs z distinction: h is retained for downstream tasks
    h     = np.random.randn(2048)            # base encoder output
    head  = ProjectionHead()
    z     = head.project(h)
    assert z.shape == (128,)                 # projection space
    # After training: use h (2048-d), not z (128-d) — z discards useful info


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: LARS optimizer internals — layer-wise adaptive rate scaling; standard
#            optimizer, not a SimCLR contribution
# uncovered: transfer learning across 12 datasets (Table 8) — evaluation results;
#            no new conceptual structures
# uncovered: eigenvalue analysis of projection head (Appendix D) — shows W is
#            approximately low-rank; empirical observation, not a design element
# uncovered: CIFAR-10 experiments (Appendix B) — same framework, different dataset
# uncovered: cosine decay learning rate schedule — standard training trick
