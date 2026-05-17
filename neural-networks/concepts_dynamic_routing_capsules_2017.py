"""
Sabour, Frosst, Hinton (2017) — "Dynamic Routing Between Capsules"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

# ── Core concept: capsule ──────────────────────────────────────────────────────
# A capsule is a group of neurons whose *activity vector* (not a scalar) encodes
# both existence (via vector length) and instantiation parameters (via orientation).
# §1: "The activities of the neurons within an active capsule represent the various
#      properties of a particular entity..."

@dataclass
class Capsule:
    """One capsule unit at a given layer position."""
    dim: int                         # dimensionality of the output vector
    activity: NDArray[np.float64]    # paper: v_j — squashed output vector, shape (dim,)
    # ||activity|| ∈ [0, 1) encodes probability of entity existence (§1)
    # orientation of activity encodes instantiation parameters: pose, texture, etc.


# ── Squashing non-linearity (§2, Eq. 1) ───────────────────────────────────────
# "short vectors get shrunk to almost zero length and long vectors get shrunk to
#  a length slightly below 1" — leaves orientation unchanged, squashes magnitude.
# v_j = (||s_j||² / (1 + ||s_j||²)) * (s_j / ||s_j||)

def squash(s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply squashing non-linearity to total capsule input s_j."""
    norm_sq: float = float(np.dot(s, s))              # ||s_j||²
    scale: float   = norm_sq / (1.0 + norm_sq)        # shrinks long vectors to < 1
    divisor: float = math.sqrt(norm_sq) + 1e-8
    factor: float  = scale / divisor                  # combined scalar multiplier
    return np.array(s * factor, dtype=np.float64)     # paper: v_j = scale * (s/||s||)


# ── Prediction vectors (§2, Eq. 2) ────────────────────────────────────────────
# Lower-level capsule i predicts the instantiation parameters of higher-level
# capsule j by applying a learned transformation matrix W_ij.
# û_{j|i} = W_ij · u_i

def predict(
    u_i: NDArray[np.float64],        # paper: u_i — output of capsule i, shape (d_in,)
    W_ij: NDArray[np.float64],       # paper: W_{ij} — weight matrix, shape (d_out, d_in)
) -> NDArray[np.float64]:
    """Compute prediction vector û_{j|i} = W_ij @ u_i."""
    return W_ij @ u_i                # paper: û_{j|i}


# ── Coupling coefficients (§2, Eq. 3) ─────────────────────────────────────────
# c_{ij} = softmax over routing logits b_i for all j in the layer above.
# They sum to 1 over all parent capsules j for a given child i.

def routing_softmax(b_i: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert routing logits b_i to coupling coefficients c_i (paper: Eq. 3)."""
    shifted: NDArray[np.float64] = np.array(b_i - b_i.max(), dtype=np.float64)
    exp_b: NDArray[np.float64]   = np.array(np.exp(shifted),  dtype=np.float64)
    total: float = float(exp_b.sum())
    return np.array(exp_b / total, dtype=np.float64)  # paper: c_{ij} for all j


# ── Agreement measure (§2) ────────────────────────────────────────────────────
# The agreement between prediction û_{j|i} and parent output v_j is their
# scalar (dot) product. Used to update routing logits: b_{ij} += û_{j|i} · v_j.

def agreement(
    u_hat_ji: NDArray[np.float64],   # prediction from i for j, shape (d,)
    v_j:      NDArray[np.float64],   # current output of parent capsule j, shape (d,)
) -> float:
    """Scalar product agreement a_{ij} = û_{j|i} · v_j (§2)."""
    return float(np.dot(u_hat_ji, v_j))


# ── Dynamic routing algorithm (§2, Procedure 1) ───────────────────────────────
# Iteratively refines coupling coefficients so child capsule outputs route to
# parent capsules whose current activity best matches their predictions.
# This replaces max-pooling with a learned, content-based routing mechanism.

class RoutingConfig(NamedTuple):
    n_lower:  int   # number of capsules in layer l
    n_upper:  int   # number of capsules in layer l+1
    dim_lower: int  # output dimensionality of each lower capsule
    dim_upper: int  # output dimensionality of each upper capsule
    n_iters:  int   # paper: r — routing iterations; paper recommends 3


def dynamic_routing(
    u_hat: NDArray[np.float64],   # predictions, shape (n_lower, n_upper, dim_upper)
                                   # paper: û_{j|i} for all (i, j) pairs
    cfg:   RoutingConfig,
) -> NDArray[np.float64]:
    """
    Routing algorithm (§2, Procedure 1).

    Returns v: shape (n_upper, dim_upper) — squashed outputs of all upper capsules.

    b_{ij}: routing logits, initialised to 0 (equal prior over all parents).
    c_{ij}: coupling coefficients — softmax over b_i, sum to 1 for each i.
    s_j:    weighted sum of predictions: s_j = Σ_i c_{ij} û_{j|i}.
    v_j:    squashed output of parent j: v_j = squash(s_j).
    After each iteration: b_{ij} += û_{j|i} · v_j  (agreement update).
    """
    b = np.zeros((cfg.n_lower, cfg.n_upper), dtype=np.float64)  # routing logits, init 0

    v = np.zeros((cfg.n_upper, cfg.dim_upper), dtype=np.float64)

    for _ in range(cfg.n_iters):
        # Step 1: coupling coefficients via routing softmax (one row per lower capsule)
        c = np.stack([routing_softmax(b[i]) for i in range(cfg.n_lower)])
        # c shape: (n_lower, n_upper); c[i] sums to 1 over j

        # Step 2: weighted sum of predictions for each upper capsule
        for j in range(cfg.n_upper):
            s_j = np.zeros(cfg.dim_upper, dtype=np.float64)
            for i in range(cfg.n_lower):
                s_j += c[i, j] * u_hat[i, j]   # paper: s_j = Σ_i c_{ij} û_{j|i}
            v[j] = squash(s_j)                  # paper: v_j = squash(s_j)

        # Step 3: update logits by agreement (skip on final iteration — no-op)
        for i in range(cfg.n_lower):
            for j in range(cfg.n_upper):
                b[i, j] += agreement(u_hat[i, j], v[j])
                # paper: b_{ij} ← b_{ij} + û_{j|i} · v_j

    return v   # paper: return v_j for all j


# ── Margin loss for digit existence (§3, Eq. 4) ───────────────────────────────
# One loss term L_k per digit class k. Encourages the k-th DigitCaps vector to
# be long when digit k is present and short when it is absent.
#
# L_k = T_k · max(0, m⁺ - ||v_k||)²  +  λ · (1-T_k) · max(0, ||v_k|| - m⁻)²
#
# m⁺ = 0.9, m⁻ = 0.1, λ = 0.5 (down-weights absent-class loss to prevent
# early collapse of all activity vectors).

M_PLUS  = 0.9   # paper: m⁺ — margin for present digit
M_MINUS = 0.1   # paper: m⁻ — margin for absent digit
LAMBDA  = 0.5   # paper: λ — down-weighting factor for absent classes


def margin_loss(
    v_k:    NDArray[np.float64],   # activity vector of digit capsule k, shape (d,)
    t_k:    float,                 # 1.0 if digit k is present, 0.0 otherwise
) -> float:
    """Margin loss L_k for a single digit capsule (§3, Eq. 4)."""
    norm = float(np.linalg.norm(v_k))
    present_loss = t_k       * max(0.0, M_PLUS  - norm) ** 2
    absent_loss  = LAMBDA * (1.0 - t_k) * max(0.0, norm - M_MINUS) ** 2
    return present_loss + absent_loss


def total_margin_loss(
    v:      NDArray[np.float64],   # all digit capsule vectors, shape (K, d)
    labels: list[float],           # T_k for each of K digit classes
) -> float:
    """Sum of margin losses over all digit capsules (§3)."""
    return sum(margin_loss(v[k], labels[k]) for k in range(len(labels)))


# ── CapsNet architecture (§4) ──────────────────────────────────────────────────
# Three-layer architecture for MNIST:
#   Conv1 → PrimaryCaps → DigitCaps
# Conv1: 256 filters, 9×9, stride 1, ReLU — converts pixels to local features.
# PrimaryCaps: 32 channels of 8D capsules, 9×9, stride 2 → 6×6 grid per channel.
#              Total: 32×6×6 = 1152 capsule outputs, each 8D.
#              Applies squash as block non-linearity (§4).
# DigitCaps: 10 capsules (one per digit class), each 16D.
#            Routing is only between PrimaryCaps and DigitCaps (§4).

@dataclass
class CapsNetConfig:
    # Conv1
    conv1_filters:  int = 256
    conv1_kernel:   int = 9
    conv1_stride:   int = 1
    # PrimaryCaps
    primary_channels: int = 32   # number of capsule types
    primary_dim:      int = 8    # paper: 8D capsules
    primary_kernel:   int = 9
    primary_stride:   int = 2
    primary_grid:     int = 6    # 6×6 spatial grid per channel
    # DigitCaps
    digit_classes:    int = 10   # one 16D capsule per digit
    digit_dim:        int = 16   # paper: 16D output vector
    # Routing
    routing_iters:    int = 3    # paper recommends 3 (Appendix A)

    @property
    def n_primary_capsules(self) -> int:
        """Total primary capsule count: 32×6×6 = 1152 (§4)."""
        return self.primary_channels * self.primary_grid * self.primary_grid


# ── Reconstruction regularizer (§4.1) ─────────────────────────────────────────
# After classification, the activity vector of the *correct* digit capsule is fed
# through a 3-layer FC decoder to reconstruct the input image.
# All other digit capsule vectors are masked to zero during training.
# Loss = sum of squared differences between reconstruction and input pixel values.
# Reconstruction loss is scaled by 0.0005 so it does not dominate margin loss.

RECONSTRUCTION_SCALE = 0.0005   # paper: reconstruction loss weight factor (§4.1)

@dataclass
class ReconstructionDecoder:
    """Three-layer FC decoder structure (§4.1, Fig. 2)."""
    input_dim:   int = 16    # DigitCaps output dimension
    hidden1_dim: int = 512
    hidden2_dim: int = 1024
    output_dim:  int = 784   # 28×28 MNIST pixel count; logistic outputs


def reconstruction_loss(
    reconstruction: NDArray[np.float64],   # decoder output, values in [0, 1], shape (784,)
    target:         NDArray[np.float64],   # original image pixel values, shape (784,)
) -> float:
    """Scaled squared-difference reconstruction loss (§4.1)."""
    return RECONSTRUCTION_SCALE * float(np.sum((reconstruction - target) ** 2))


# ── Routing-by-agreement vs. max-pooling (§1, §7) ─────────────────────────────
# Max-pooling: child neuron routes to exactly one parent (the max in its pool),
#              discarding all positional information within the pool.
# Routing-by-agreement: child distributes its output across all potential parents
#              with soft weights c_{ij} that strengthen when prediction û_{j|i}
#              matches parent output v_j. Functions as a parallel attention
#              mechanism (§6) that implements "explaining away".

class RoutingMechanism:
    """Conceptual comparison between routing strategies (§1)."""
    name: str

MAX_POOLING    = RoutingMechanism()  # hard, positional info lost, viewpoint-brittle
ROUTING_BY_AGR = RoutingMechanism()  # soft, preserves pose, implements explaining away
MAX_POOLING.name    = "max-pooling"
ROUTING_BY_AGR.name = "routing-by-agreement"


# ── Place-coding vs. rate-coding of position (§1) ─────────────────────────────
# Low-level capsules: *which* capsule is active encodes location (place-coding).
# High-level capsules: real-valued components of the output vector encode
#                      positional information (rate-coding).
# As hierarchy deepens, more degrees of freedom → higher-dimensional capsules.

PlaceCoding = tuple[int, int]    # (row, col) grid position of active capsule
RateCoding  = NDArray[np.float64]  # real-valued pose components within capsule vector


# ── Instantiation parameters encoded by capsule vectors (§1, §5.1) ────────────
# Individual dimensions of a 16D DigitCaps vector learn to represent:
#   scale and thickness, stroke thickness, localized skew,
#   width and translation, length of ascender/loop for specific digits.
# Verified by perturbing one dimension at a time and inspecting decoder output.

INSTANTIATION_PARAMS = [
    "scale_and_thickness",
    "localized_part",
    "stroke_thickness",
    "localized_skew",
    "width_and_translation",
]   # subset from Table 2; 16D total, each encodes a different variation


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_squash_short_vector() -> None:
    # Short vectors should be shrunk toward zero (§2)
    s = np.array([0.01, 0.01, 0.01])
    v = squash(s)
    assert float(np.linalg.norm(v)) < float(np.linalg.norm(s))


def test_example_squash_long_vector() -> None:
    # Long vectors should have magnitude < 1 after squashing (§2)
    s = np.array([10.0, 0.0, 0.0])
    v = squash(s)
    assert float(np.linalg.norm(v)) < 1.0
    # Orientation should be preserved
    assert float(np.dot(v / np.linalg.norm(v), s / np.linalg.norm(s))) > 0.999


def test_example_routing_softmax_sums_to_one() -> None:
    # Coupling coefficients must sum to 1 for each lower capsule i (§2, Eq. 3)
    b_i = np.array([0.3, -0.1, 0.7, 0.2])
    c_i = routing_softmax(b_i)
    assert abs(c_i.sum() - 1.0) < 1e-9
    assert (c_i >= 0).all()


def test_example_dynamic_routing_returns_correct_shape() -> None:
    # Routing algorithm returns one output vector per upper capsule (§2, Procedure 1)
    cfg = RoutingConfig(n_lower=4, n_upper=3, dim_lower=8, dim_upper=16, n_iters=3)
    rng = np.random.default_rng(42)
    u_hat = rng.normal(size=(cfg.n_lower, cfg.n_upper, cfg.dim_upper))
    v = dynamic_routing(u_hat, cfg)
    assert v.shape == (cfg.n_upper, cfg.dim_upper)
    # All output vectors must have length < 1 (squash guarantee)
    for j in range(cfg.n_upper):
        assert float(np.linalg.norm(v[j])) < 1.0


def test_example_margin_loss_present_digit() -> None:
    # When digit is present (t_k=1) and ||v_k|| >= m⁺, loss should be 0 (§3)
    v_k = np.array([0.0, 0.95, 0.0])   # norm ≈ 0.95 > m⁺=0.9
    assert margin_loss(v_k, t_k=1.0) == 0.0


def test_example_margin_loss_absent_digit() -> None:
    # When digit is absent (t_k=0) and ||v_k|| <= m⁻, loss should be 0 (§3)
    v_k = np.array([0.05, 0.0, 0.0])   # norm=0.05 < m⁻=0.1
    assert margin_loss(v_k, t_k=0.0) == 0.0


def test_example_capsnet_primary_capsule_count() -> None:
    # PrimaryCaps: 32 channels × 6×6 grid = 1152 total capsules (§4)
    cfg = CapsNetConfig()
    assert cfg.n_primary_capsules == 32 * 6 * 6 == 1152


def test_example_reconstruction_loss_scaling() -> None:
    # Reconstruction loss is scaled by 0.0005 to not dominate margin loss (§4.1)
    recon  = np.zeros(784)
    target = np.ones(784)
    loss = reconstruction_loss(recon, target)
    assert abs(loss - RECONSTRUCTION_SCALE * 784.0) < 1e-9


def test_example_agreement_positive_when_aligned() -> None:
    # Prediction and parent output pointing in the same direction → positive agreement (§2)
    u_hat_ji = np.array([1.0, 0.0, 0.0])
    v_j      = np.array([0.9, 0.0, 0.0])
    assert agreement(u_hat_ji, v_j) > 0.0


def test_example_agreement_negative_when_opposing() -> None:
    # Opposing prediction and parent output → negative agreement → logit decreases (§2)
    u_hat_ji = np.array([1.0, 0.0, 0.0])
    v_j      = np.array([-0.9, 0.0, 0.0])
    assert agreement(u_hat_ji, v_j) < 0.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Conv1 layer forward pass — standard convolution; not the paper's contribution
# uncovered: PrimaryCaps convolutional implementation — standard conv + reshape + squash; not novel
# uncovered: full CapsNet training loop — TensorFlow + Adam; engineering, not core idea
# uncovered: MultiMNIST dataset generation — random overlay + 4-pixel shift; procedural
# uncovered: affNIST affine transformation robustness experiment — evaluation protocol only
# uncovered: CIFAR-10 "none-of-the-above" routing category — brief experiment note, no equations
# uncovered: routing convergence analysis (Appendix A) — empirical plot of logit change over epochs
# uncovered: smallNORB and SVHN experiments — same architecture, results only, no new concepts
# uncovered: biological motivation for routing (Olshausen 1993, Hinton 1981) — cited, not modelled
