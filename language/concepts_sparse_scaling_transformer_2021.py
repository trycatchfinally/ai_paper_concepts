"""
Jaszczur et al. (2021) — "Sparse is Enough in Scaling Transformers"
NeurIPS 2021.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
import numpy as np
from typing import NamedTuple

# ---------------------------------------------------------------------------
# Section 3.1  Sparse Feedforward Layer — dynamic sparsity via a controller
# ---------------------------------------------------------------------------
#
# Baseline FF block: y = max(0, xW1 + b1) @ W2 + b2
# ReLU creates many zeros in the middle activation. The paper exploits this:
# for each block of N neurons, only 1 is allowed to be non-zero at inference.

class SparseFFParams(NamedTuple):
    W1: np.ndarray   # (d_model, d_ff)   — first dense layer
    b1: np.ndarray   # (d_ff,)
    W2: np.ndarray   # (d_ff, d_model)   — second dense layer
    b2: np.ndarray   # (d_model,)
    C1: np.ndarray   # (d_model, d_lowrank)  — controller bottleneck
    C2: np.ndarray   # (d_lowrank, d_ff)


def sparse_ff_controller(x: np.ndarray, C1: np.ndarray, C2: np.ndarray, N: int) -> np.ndarray:
    """
    Controller (Eq. in Section 3.1):
        Controller(x) = argmax(Reshape(x @ C1 @ C2, (-1, N)))

    Projects x through low-rank bottleneck (d_model → d_lowrank → d_ff),
    then picks the argmax index within each block of N — yielding a one-hot
    selection mask over d_ff / N blocks.

    d_lowrank is typically d_model / N, keeping the controller cheap.
    """
    d_ff = C2.shape[1]
    logits = x @ C1 @ C2          # (d_ff,) — controller logits
    blocks = logits.reshape(-1, N)  # (d_ff // N, N) — one block per group
    winners = np.argmax(blocks, axis=1)   # (d_ff // N,) — winner index in each block

    # Build sparse mask: 1 at winner position, 0 elsewhere in each block
    mask = np.zeros(d_ff)
    for blk_idx, winner in enumerate(winners):
        mask[blk_idx * N + winner] = 1.0
    return mask   # (d_ff,) — binary selection mask


def sparse_ff_forward(x: np.ndarray, params: SparseFFParams, N: int) -> np.ndarray:
    """
    SparseFFN(x) = (max(0, xW1 + b1) ⊙ mask) @ W2 + b2

    At inference: only 1/N columns of W1 and rows of W2 are loaded from memory,
    giving 1/N FLOP reduction in the feedforward block.
    """
    mask = sparse_ff_controller(x, params.C1, params.C2, N)  # dynamic per-token
    pre_act = np.maximum(0.0, x @ params.W1 + params.b1)     # (d_ff,)
    Y_sparse = pre_act * mask                                  # ⊙ element-wise
    return Y_sparse @ params.W2 + params.b2  # type: ignore[no-any-return]  # (d_model,)


# ---------------------------------------------------------------------------
# Section 3.2  Sparse QKV Layer — multiplicative + convolutional layers
# ---------------------------------------------------------------------------
#
# Problem: QKV dense layers have d_model² parameters. ReLU trick doesn't apply.
# Solution: replace each dense layer with:
#   1. A multiplicative layer (arbitrary permutation, fewer params)
#   2. A convolutional layer (per-head processing)
#
# Multiplicative layer (Eq. in Section 3.2):
#   y_{s,m} = Σ_i x_i D_{i,s} E_{i,m}
# where D ∈ R^{d_model × S}, E ∈ R^{d_model × M}, M = d_model / S

class MultiplicativeLayerParams(NamedTuple):
    D: np.ndarray   # (d_model, S) — module-selection weights
    E: np.ndarray   # (d_model, M) — intra-module weights


def multiplicative_layer(x: np.ndarray, params: MultiplicativeLayerParams) -> np.ndarray:
    """
    Output y ∈ R^{S × M}.

    Theorem 1 (Section 3.2): for any bijection f: {1..d_model} → {1..S}×{1..M}
    there exist D, E such that y_{f(i)} = x_i — i.e., the layer can represent
    any permutation. This ensures each attention head can access any part of
    the embedding despite operating on a module-sized slice.

    Parameter count: d_model*S + d_model*M = d_model*(S + M)  vs d_model² dense.
    For optimal S ≈ sqrt(d_model): params ∝ d_model^1.5 instead of d_model^2.
    """
    D, E = params.D, params.E
    # y_{s,m} = Σ_i x_i D_{i,s} E_{i,m}
    # Efficient: (x^T D)^T ⊗ ... but numpy einsum is clearest
    return np.einsum("i,is,im->sm", x, D, E)  # type: ignore[no-any-return]  # (S, M)


def sparse_qkv_forward(
    x: np.ndarray,            # (L, d_model) — token sequence
    mult_params: MultiplicativeLayerParams,
    # conv_params omitted — see uncovered list
    S: int,                   # number of modules == number of attention heads
) -> np.ndarray:
    """
    Q = convQ(mult(x)), K = convK(mult(x)), V = convV(mult(x))
    Output dense layer is removed.

    Each module in S corresponds to one attention head (Section 3.2, interpretation).
    The multiplicative layer allows heads to access arbitrary embedding dimensions
    rather than a fixed predetermined slice.
    """
    L = x.shape[0]
    out = np.zeros((L, S, x.shape[1] // S))  # placeholder for module outputs
    for t in range(L):
        out[t] = multiplicative_layer(x[t], mult_params)  # (S, M)
    return out   # (L, S, M) — ready for per-head convolution


# ---------------------------------------------------------------------------
# Section 3.3  Sparse Loss Layer
# ---------------------------------------------------------------------------

def sparse_loss_layer(
    x: np.ndarray,              # (d_model,) — final hidden state
    mult_params: MultiplicativeLayerParams,
    vocab_size: int,
) -> np.ndarray:
    """
    Replace the dense d_model → vocab_size projection with a multiplicative layer.
    Trades a small perplexity increase for faster decoding (Table 7, Appendix 6.2).
    """
    # Stub: full implementation would project multiplicative output to vocab
    S, M = mult_params.D.shape[1], mult_params.E.shape[1]
    intermediate = multiplicative_layer(x, mult_params)  # (S, M)
    flat = intermediate.flatten()   # (S*M,) == d_model
    # Final projection to vocab_size not shown (same multiplicative structure)
    return flat[:vocab_size]  # shape stub


# ---------------------------------------------------------------------------
# Complexity summary (Section 1 table)
# ---------------------------------------------------------------------------

def decoding_complexity(d_model: int, d_ff: int) -> dict[str, float]:
    """
    FLOPs per token for one decoder block (excluding attention ops).

    Dense baseline: 4*d_model² + 2*d_model*d_ff
    Sparse FF+QKV:  8*d_model^1.5 + 4*d_model^1.5 + 4*d_model^1.5
                   (asymptotic — see Section 1 analysis)
    """
    dense_qkv = 4 * d_model ** 2     # 4 dense d_model×d_model layers
    dense_ff  = 2 * d_model * d_ff   # two FF matrices
    dense_total = dense_qkv + dense_ff

    # After sparsification, QKV scales as d_model^1.5
    sparse_qkv = 8 * (d_model ** 1.5)
    # FF with N=64: only 1/N of weights loaded
    sparse_ff  = 2 * d_model * d_ff / 64.0
    sparse_total = sparse_qkv + sparse_ff

    return {
        "dense_flops": dense_total,
        "sparse_flops": sparse_total,
        "speedup_ratio": dense_total / sparse_total,
    }


# ---------------------------------------------------------------------------
# Examples / tests
# ---------------------------------------------------------------------------

def test_example_sparse_ff_mask_is_binary() -> None:
    """Controller must output a binary mask with exactly 1 nonzero per block."""
    rng = np.random.default_rng(0)
    d_model, d_ff, N = 16, 64, 8
    d_lowrank = d_model // N
    C1 = rng.standard_normal((d_model, d_lowrank))
    C2 = rng.standard_normal((d_lowrank, d_ff))
    x = rng.standard_normal(d_model)
    mask = sparse_ff_controller(x, C1, C2, N)
    # Each block of N should have exactly one 1
    blocks = mask.reshape(-1, N)
    assert np.all(blocks.sum(axis=1) == 1), "exactly one active per block"
    assert set(np.unique(mask)).issubset({0.0, 1.0}), "mask must be binary"


def test_example_multiplicative_layer_output_shape() -> None:
    rng = np.random.default_rng(1)
    d_model, S = 32, 4
    M = d_model // S
    params = MultiplicativeLayerParams(
        D=rng.standard_normal((d_model, S)),
        E=rng.standard_normal((d_model, M)),
    )
    x = rng.standard_normal(d_model)
    y = multiplicative_layer(x, params)
    assert y.shape == (S, M), f"expected ({S}, {M}), got {y.shape}"


def test_example_sparse_speedup_grows_with_scale() -> None:
    """Table 1: speedup is much larger for 17B than 800M model."""
    stats_800m = decoding_complexity(d_model=1024, d_ff=4096)
    stats_17b  = decoding_complexity(d_model=9216, d_ff=9216 * 4)
    assert stats_17b["speedup_ratio"] > stats_800m["speedup_ratio"], (
        "sparsity benefit grows with d_model because dense cost is d_model², "
        "sparse cost is d_model^1.5"
    )


def test_example_complexity_stats() -> None:
    stats = decoding_complexity(d_model=1024, d_ff=4096)
    assert stats["dense_flops"] > stats["sparse_flops"]


# uncovered: Gumbel-Softmax straight-through estimator for training — gradient trick for discrete argmax; key for trainability but no new structure
# uncovered: Terraformer architecture (reversible layers + LSH attention + SRU) — Section 4; engineering combination of prior techniques
# uncovered: reversible decoder blocks — RevNet idea applied to Terraformer; see Reformer paper for concept
# uncovered: Simple Recurrent Units (SRU) for recurrence — Section 4.3; imported from Lei et al. 2017
# uncovered: Theorem 1 permutation-representability proof — purely algebraic; sketch in Appendix 6.1
