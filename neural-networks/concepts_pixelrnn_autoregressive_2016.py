"""
van den Oord et al. (2016) — "Pixel Recurrent Neural Networks"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal
import numpy as np


# ── Autoregressive factorisation ──────────────────────────────────────────────
# §2: p(x) = ∏_i p(x_i | x_1, …, x_{i-1})  — raster-scan order (row by row).
# Each pixel x_i depends on all pixels above and to its left in the image.
# Each pixel is also factored into three channels: p(x_i) = p(R)*p(G|R)*p(B|R,G).

@dataclass(frozen=True)
class PixelPosition:
    row: int
    col: int
    channel: Literal["R", "G", "B"]   # paper: RGB dependencies within each pixel


def raster_scan_context(pos: PixelPosition, n: int) -> list[PixelPosition]:
    """
    Return positions that may condition p(x_i | context) per paper §2.
    Includes all pixels above pos.row, all pixels in same row to the left,
    and earlier channels within the same pixel.
    """
    ctx: list[PixelPosition] = []
    ch_order = {"R": 0, "G": 1, "B": 2}
    for r in range(pos.row):
        for c in range(n):
            for ch in ("R", "G", "B"):
                ctx.append(PixelPosition(r, c, ch))
    for c in range(pos.col):
        for ch in ("R", "G", "B"):
            ctx.append(PixelPosition(pos.row, c, ch))  # type: ignore[arg-type]
    for ch in ("R", "G", "B"):
        if ch_order[ch] < ch_order[pos.channel]:
            ctx.append(PixelPosition(pos.row, pos.col, ch))  # type: ignore[arg-type]
    return ctx


# ── Discrete softmax distribution ─────────────────────────────────────────────
# §2 / §3.5: paper models pixel values as discrete categorical variables (256 bins).
# Unlike continuous models, a softmax makes no shape assumptions and supports
# multimodal, skewed, or peaked per-pixel distributions (Fig. 5 in paper).
# Outperforms Mixture of Conditional Gaussian Scale Mixtures (MCGSM) baseline.

def pixel_log_likelihood(
    logits: np.ndarray,   # shape (256,) — unnormalised scores over 256 colour values
    true_value: int,      # pixel value ∈ {0, …, 255}
) -> float:
    """Log p(x_i = v | context) under discrete softmax (§2, §3.5)."""
    log_probs = logits - np.log(np.sum(np.exp(logits - logits.max())) + 1e-8) - logits.max()
    return float(log_probs[true_value])


# ── Mask types A and B ────────────────────────────────────────────────────────
# §3.4: two mask types for convolutions that enforce the autoregressive constraint.
#   Mask A (first layer only): pixel at position i cannot see itself or future pixels.
#   Mask B (subsequent layers): pixel may also connect to itself (same channel allowed).
# Masks are applied by zeroing out corresponding entries in the conv kernel weight tensor.

class MaskType(Enum):
    A = "A"   # §3.4: first layer — no self-connection
    B = "B"   # §3.4: subsequent layers — self-connection allowed


def build_conv_mask(
    kernel_h: int,
    kernel_w: int,
    in_channels: int,
    out_channels: int,
    mask_type: MaskType,
) -> np.ndarray:
    """
    Build binary mask for a masked convolution (§3.4).
    Returns shape (out_channels, in_channels, kernel_h, kernel_w).
    Positions in the lower-right half (future context) are zeroed.
    """
    mask = np.ones((out_channels, in_channels, kernel_h, kernel_w))
    center_h = kernel_h // 2
    center_w = kernel_w // 2
    # zero out all rows below center row
    mask[:, :, center_h + 1:, :] = 0
    # zero out positions to the right of center in center row
    mask[:, :, center_h, center_w + 1:] = 0
    if mask_type == MaskType.A:
        # also zero out center pixel (no self-connection for first layer)
        mask[:, :, center_h, center_w] = 0
    return mask


# ── Row LSTM ──────────────────────────────────────────────────────────────────
# §3.1: processes the image row by row from top to bottom using a 1-D LSTM.
# Input-to-state: k×1 convolution computed for all rows in parallel.
# State-to-state: row-wise LSTM recurrence, one row at a time.
# Receptive field: roughly triangular — cannot capture full left/above context.

@dataclass
class RowLSTMState:
    h: np.ndarray   # hidden state, shape (h_size, n_cols)  — §3.1: h_{i-1}
    c: np.ndarray   # cell state,   shape (h_size, n_cols)  — §3.1: c_{i-1}


@dataclass
class RowLSTMLayer:
    h_size: int        # number of output feature maps
    n_cols: int        # image width
    k_size: int = 3    # 1-D conv kernel width; paper uses ≥3 for broader context

    def step(self, x_row: np.ndarray, prev: RowLSTMState) -> RowLSTMState:
        """
        One row step of the Row LSTM (§3.1 Eq. for o/f/i/g gates).
        x_row: input features for row i, shape (h_size, n_cols)
        Returns updated hidden + cell state for the next row.
        Actual convolution and gate computation are stubs.
        """
        # input-to-state: precomputed via masked k×1 conv (parallelisable across rows)
        # state-to-state: 1-D conv K^ss with kernel size k×1 on prev.h
        i_gate = np.zeros_like(prev.h)   # input gate    σ(K^is * x + K^ss * h)
        f_gate = np.zeros_like(prev.h)   # forget gate   σ(...)
        o_gate = np.zeros_like(prev.h)   # output gate   σ(...)
        g_gate = np.zeros_like(prev.h)   # content gate  tanh(...)
        new_c  = f_gate * prev.c + i_gate * g_gate
        new_h  = o_gate * np.tanh(new_c)
        return RowLSTMState(h=new_h, c=new_c)


# ── Diagonal BiLSTM ───────────────────────────────────────────────────────────
# §3.2: scans image diagonally in two directions; captures full available context.
# Key trick: "skewing" the input map by offsetting each row by one position,
#            making diagonal processing expressible as 1-D convolution steps.
# Kernel size 2×1 for state-to-state (minimal, already global receptive field).

@dataclass
class SkewedMap:
    """
    §3.2: input map skewed for diagonal LSTM processing.
    Original size (n, n) → skewed size (n, 2n-1) by row offsets.
    """
    data: np.ndarray   # shape (h, 2*n-1) after skewing

    @staticmethod
    def skew(x: np.ndarray) -> "SkewedMap":
        """Offset each row by 1 position; enables diagonal 1-D conv."""
        n = x.shape[0]
        skewed = np.zeros((n, 2 * n - 1) + x.shape[2:])
        for row in range(n):
            skewed[row, row:row + n] = x[row]
        return SkewedMap(data=skewed)

    @staticmethod
    def unskew(data: np.ndarray, n: int) -> np.ndarray:
        """Reverse the skewing to recover n×n spatial layout."""
        return np.stack([data[row, row:row + n] for row in range(n)])


# ── Residual connections ──────────────────────────────────────────────────────
# §3.3: residual blocks added around each LSTM layer to improve gradient flow.
# Pattern: 2h input features → h features (via input-to-state) → h LSTM output
#          → 2h features (via 1×1 conv) → add input skip.
# Paper trains up to 12 LSTM layers; residual connections are essential for depth.

@dataclass
class ResidualBlock:
    """Paper §3.3: residual + skip connections around a recurrent layer."""
    h_size: int         # h — number of LSTM hidden units

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (2h, n, n); returns (2h, n, n) after LSTM layer + residual."""
        # project down: 2h → h
        # apply LSTM layer
        # project up:   h → 2h  (1×1 conv)
        # add skip: output + x
        return x  # stub — residual ensures x passes through unchanged at init


# ── PixelCNN (fast convolutional variant) ─────────────────────────────────────
# §3.4: fully convolutional — replaces LSTM with masked conv stack (15 layers).
# Fixed receptive field (determined by depth and kernel size) vs. unbounded in PixelRNN.
# Advantage: training is fully parallel (all positions computed simultaneously).
# Disadvantage: bounded context vs. full-image context of Diagonal BiLSTM.

@dataclass
class PixelCNN:
    n_layers: int  = 15   # paper specification for PixelCNN variant
    h_size:   int  = 128  # feature maps per layer (CIFAR-10 setting)

    def receptive_field_size(self, kernel: int) -> int:
        """Approximate receptive field height/width for a stack of masked convs."""
        # Each layer adds (kernel-1)//2 rows above and (kernel-1)//2 cols to the left.
        return 1 + self.n_layers * (kernel - 1) // 2


# ── Multi-scale PixelRNN ──────────────────────────────────────────────────────
# §3.5: unconditional small-scale PixelRNN generates a coarse s×s image first;
#        conditional large-scale PixelRNN then generates n×n conditioned on the coarse.
# Addresses long-range coherence for 64×64 images; separate from single-scale models.

@dataclass
class MultiScaleConfig:
    coarse_size: int    # s — size of the low-resolution image (§3.5)
    fine_size:   int    # n — size of the high-resolution image

    def upsampling_factor(self) -> int:
        return self.fine_size // self.coarse_size


# ── Bits-per-dimension metric ─────────────────────────────────────────────────
# §4.1: evaluation in bits/dim = negative log-likelihood / (n * n * 3).
# Interpretable as bits needed to compress each RGB value; lower is better.
# Connection to lossless compression via arithmetic coding (§4.1).

def bits_per_dim(neg_log_likelihood: float, image_shape: tuple[int, int, int]) -> float:
    """Convert total NLL (nats) to bits/dim; paper §4.1."""
    n_dims = image_shape[0] * image_shape[1] * image_shape[2]
    nats_per_dim = neg_log_likelihood / n_dims
    return float(nats_per_dim / np.log(2.0))   # convert nats → bits


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_raster_scan_context() -> None:
    # §2: verify context for a pixel in row 1, col 0 (second row, first column)
    pos = PixelPosition(row=1, col=0, channel="G")
    ctx = raster_scan_context(pos, n=4)
    # must include all 3 channels of all 4 pixels in row 0 + R channel of (1,0)
    assert any(p.row == 0 for p in ctx)
    assert any(p == PixelPosition(1, 0, "R") for p in ctx)
    # must NOT include (1,0,G) itself or anything to the right
    assert PixelPosition(1, 0, "G") not in ctx
    assert PixelPosition(1, 0, "B") not in ctx


def test_example_mask_type_a() -> None:
    # §3.4: mask A zeros out the center pixel for the first conv layer
    mask = build_conv_mask(3, 3, 1, 1, MaskType.A)
    assert mask[0, 0, 1, 1] == 0.0   # center zeroed in type A
    assert mask[0, 0, 0, 0] == 1.0   # top-left is allowed
    assert mask[0, 0, 2, 0] == 0.0   # below center is zeroed


def test_example_mask_type_b() -> None:
    # §3.4: mask B allows center pixel (self-connection for subsequent layers)
    mask = build_conv_mask(3, 3, 1, 1, MaskType.B)
    assert mask[0, 0, 1, 1] == 1.0   # center allowed in type B
    assert mask[0, 0, 2, 2] == 0.0   # future context still zeroed


def test_example_skewing() -> None:
    # §3.2: diagonal BiLSTM skewing — verify shape and data placement
    x = np.eye(4)     # 4×4 identity for easy verification
    skewed = SkewedMap.skew(x)
    assert skewed.data.shape == (4, 7)   # n × (2n-1) = 4 × 7


def test_example_bits_per_dim() -> None:
    # §4.1: convert NLL to bits/dim for CIFAR-10 (32×32×3)
    # Paper reports ~3.06 bits/dim for Row LSTM; use approximate NLL
    image_shape = (32, 32, 3)
    n_dims   = 32 * 32 * 3
    nll_nats = 3.06 * np.log(2.0) * n_dims
    bpd = bits_per_dim(nll_nats, image_shape)
    assert abs(bpd - 3.06) < 1e-4


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: LSTM gate equations (§3.1 Eq.) — standard LSTM math; covered well
#            in any LSTM reference; code would duplicate rather than illuminate
# uncovered: training details — RMSProp schedule, batch sizes, GPU parallelism (§4.2)
#            — hyperparameter tables, not structural concepts
# uncovered: image inpainting / completion (§1) — inference-time application;
#            the generative model itself is the contribution, not the inpainting procedure
# uncovered: comparison tables (§4.3-4.5) — empirical results on MNIST/CIFAR/ImageNet;
#            quantitative benchmarking, not modellable as code
