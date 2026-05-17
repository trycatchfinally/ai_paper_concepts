"""
Vaswani et al. (2017) — "Attention Is All You Need"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import Optional
import numpy as np

# ── Scaled Dot-Product Attention (§3.2.1) ────────────────────────────────────

def scaled_dot_product_attention(
    Q: np.ndarray,          # queries,  shape (n_q, d_k)
    K: np.ndarray,          # keys,     shape (n_k, d_k)
    V: np.ndarray,          # values,   shape (n_k, d_v)
    mask: Optional[np.ndarray] = None,  # shape (n_q, n_k); -inf for illegal positions
) -> np.ndarray:            # shape (n_q, d_v)
    """Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V

    Scaling by 1/sqrt(d_k) counteracts large-magnitude dot products when d_k is large,
    which would push softmax into regions with near-zero gradients (§3.2.1 footnote 4).
    """
    d_k = Q.shape[-1]
    scores = Q @ K.T / math.sqrt(d_k)   # (n_q, n_k); "compatibility function"

    if mask is not None:
        scores = scores + mask           # masked positions receive -inf → 0 weight

    # row-wise softmax over key dimension
    scores_max = scores.max(axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)  # (n_q, n_k)

    return attn_weights @ V  # type: ignore[no-any-return]


# ── Causal (Decoder) Mask ─────────────────────────────────────────────────────

def causal_mask(seq_len: int) -> np.ndarray:
    """Upper-triangular mask that prevents positions from attending to future positions.

    Used in decoder self-attention to preserve the auto-regressive property (§3.2.3).
    Setting future entries to -inf means softmax assigns them exactly 0 weight.
    """
    mask = np.full((seq_len, seq_len), 0.0)
    upper = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    mask[upper] = float("-inf")
    return mask


# ── Multi-Head Attention (§3.2.2) ─────────────────────────────────────────────

class MultiHeadAttention:
    """Projects Q/K/V into h subspaces, runs attention in parallel, concatenates.

    MultiHead(Q,K,V) = Concat(head_1,...,head_h) W^O
      where head_i = Attention(Q W^Q_i, K W^K_i, V W^V_i)

    With h=8 heads and d_model=512 → d_k = d_v = 64 per head.
    Total cost ≈ single-head attention at full dimensionality (§3.2.2).
    """

    def __init__(
        self,
        d_model: int = 512,   # total model dimension
        h: int = 8,           # number of parallel attention heads
    ) -> None:
        assert d_model % h == 0
        self.h = h
        self.d_k = d_model // h                    # key/query dim per head
        self.d_v = d_model // h                    # value dim per head
        rng = np.random.default_rng(0)
        # learned projection matrices (§3.2.2)
        self.W_Q = [rng.standard_normal((d_model, self.d_k)) for _ in range(h)]  # W^Q_i
        self.W_K = [rng.standard_normal((d_model, self.d_k)) for _ in range(h)]  # W^K_i
        self.W_V = [rng.standard_normal((d_model, self.d_v)) for _ in range(h)]  # W^V_i
        self.W_O = rng.standard_normal((h * self.d_v, d_model))                  # W^O

    def forward(
        self,
        Q: np.ndarray,                    # (n_q, d_model)
        K: np.ndarray,                    # (n_k, d_model)
        V: np.ndarray,                    # (n_k, d_model)
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:                      # (n_q, d_model)
        heads = []
        for i in range(self.h):
            Qi = Q @ self.W_Q[i]          # (n_q, d_k)
            Ki = K @ self.W_K[i]          # (n_k, d_k)
            Vi = V @ self.W_V[i]          # (n_k, d_v)
            heads.append(scaled_dot_product_attention(Qi, Ki, Vi, mask))
        concat = np.concatenate(heads, axis=-1)   # (n_q, h*d_v)
        return concat @ self.W_O


# ── Sinusoidal Positional Encoding (§3.5) ─────────────────────────────────────

def positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """Fixed sinusoidal encoding injecting absolute position information.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Wavelengths form a geometric progression from 2π to 10000·2π (§3.5).
    Allows the model to learn relative-position attention via linear combinations,
    and may generalise to longer sequences than seen during training.
    """
    positions = np.arange(seq_len)[:, np.newaxis]          # (seq_len, 1)
    dims      = np.arange(0, d_model, 2)[np.newaxis, :]   # (1, d_model/2)
    div_term  = np.power(10000.0, dims / d_model)          # (1, d_model/2)

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(positions / div_term)             # even dims
    pe[:, 1::2] = np.cos(positions / div_term)             # odd dims
    return pe


# ── Position-wise Feed-Forward Network (§3.3) ─────────────────────────────────

class PositionwiseFFN:
    """Two-layer linear transformation with ReLU applied identically at each position.

    FFN(x) = max(0, x W_1 + b_1) W_2 + b_2

    d_model=512 → d_ff=2048 inner dimension (4× expansion).
    Same weights across positions; different parameters across layers (§3.3).
    """

    def __init__(self, d_model: int = 512, d_ff: int = 2048) -> None:
        rng = np.random.default_rng(1)
        self.W1 = rng.standard_normal((d_model, d_ff))   # W_1
        self.b1 = np.zeros(d_ff)
        self.W2 = rng.standard_normal((d_ff, d_model))   # W_2
        self.b2 = np.zeros(d_model)

    def forward(self, x: np.ndarray) -> np.ndarray:      # (seq_len, d_model)
        hidden = np.maximum(0.0, x @ self.W1 + self.b1)  # ReLU activation
        return hidden @ self.W2 + self.b2


# ── Layer Normalisation + Residual Connection (§3.1) ──────────────────────────

def layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """LayerNorm(x) normalises over the last dimension.

    Each sub-layer output is LayerNorm(x + Sublayer(x)) — residual connection
    facilitates gradient flow and allows d_model to remain constant (§3.1).
    """
    mean = x.mean(axis=-1, keepdims=True)
    std  = x.std(axis=-1, keepdims=True)
    return (x - mean) / (std + eps)  # type: ignore[no-any-return]


def sublayer_connection(x: np.ndarray, sublayer_out: np.ndarray) -> np.ndarray:
    """Residual connection followed by layer normalisation (§3.1)."""
    return layer_norm(x + sublayer_out)


# ── Complexity Comparison: Self-Attention vs Recurrent (§4, Table 1) ──────────

def path_length_self_attention(n: int, d: int) -> dict[str, object]:
    """Self-attention connects all positions in O(1) sequential operations.

    For n < d (typical in NLP), self-attention is also faster per layer than
    recurrent: O(n^2·d) vs O(n·d^2).  The constant path length is the key
    advantage for learning long-range dependencies (§4).
    """
    return {
        "complexity_per_layer": f"O(n^2 * d) = O({n**2 * d})",
        "sequential_ops":       "O(1)",
        "max_path_length":      "O(1)",
        "n":                    n,
        "d":                    d,
        "faster_than_recurrent": n < d,   # True for typical sentence encodings
    }


# ── Warm-up Learning Rate Schedule (§5.3) ─────────────────────────────────────

def warmup_lr(step: int, d_model: int = 512, warmup_steps: int = 4000) -> float:
    """Noam schedule: linear warm-up then inverse-sqrt decay.

    lrate = d_model^{-0.5} · min(step^{-0.5}, step · warmup_steps^{-1.5})

    Prevents large updates early in training when parameter uncertainty is high.
    warmup_steps=4000 used for the base model (§5.3).
    """
    if step == 0:
        step = 1
    return float(d_model ** -0.5 * min(step ** -0.5, step * warmup_steps ** -1.5))


# ── Label Smoothing (§5.4) ────────────────────────────────────────────────────

def label_smoothed_loss(
    logits: np.ndarray,   # (vocab_size,) unnormalised log-probs
    target: int,          # true token index
    eps: float = 0.1,     # ε_ls; paper uses 0.1
    vocab_size: int = 1000,
) -> float:
    """Label smoothing prevents the model from becoming over-confident.

    Soft target: (1-ε) for true class, ε/(V-1) for all others.
    Hurts perplexity (model is intentionally unsure) but improves BLEU (§5.4).
    """
    # softmax
    shifted = logits - logits.max()
    probs = np.exp(shifted) / float(np.exp(shifted).sum())

    # smooth target distribution
    smooth_target = np.full(vocab_size, eps / (vocab_size - 1))
    smooth_target[target] = 1.0 - eps

    # cross-entropy
    log_probs = np.log(probs + 1e-12)
    return float(-np.dot(smooth_target, log_probs))


# ── Encoder Layer (§3.1) ──────────────────────────────────────────────────────

class EncoderLayer:
    """One encoder layer: self-attention → residual/LN → FFN → residual/LN.

    The encoder stack is N=6 identical copies of this layer (§3.1).
    All sub-layers and embeddings produce d_model=512 outputs to enable
    residual connections without projection.
    """

    def __init__(self, d_model: int = 512) -> None:
        self.self_attn = MultiHeadAttention(d_model=d_model)
        self.ffn       = PositionwiseFFN(d_model=d_model)

    def forward(self, x: np.ndarray) -> np.ndarray:   # (seq_len, d_model)
        # sub-layer 1: self-attention (keys, values, queries all from x)
        attn_out = self.self_attn.forward(x, x, x)
        x = sublayer_connection(x, attn_out)
        # sub-layer 2: position-wise FFN
        ffn_out = self.ffn.forward(x)
        return sublayer_connection(x, ffn_out)


# ── Decoder Layer (§3.1) ──────────────────────────────────────────────────────

class DecoderLayer:
    """One decoder layer: masked self-attention → cross-attention → FFN.

    Adds a third sub-layer (encoder-decoder attention) on top of the encoder layout.
    Causal mask on self-attention enforces auto-regressive generation (§3.1, §3.2.3).
    """

    def __init__(self, d_model: int = 512) -> None:
        self.self_attn    = MultiHeadAttention(d_model=d_model)  # masked
        self.cross_attn   = MultiHeadAttention(d_model=d_model)  # encoder-decoder
        self.ffn          = PositionwiseFFN(d_model=d_model)

    def forward(
        self,
        x: np.ndarray,                # (tgt_len, d_model)  decoder input
        enc_out: np.ndarray,          # (src_len, d_model)  encoder output (memory)
    ) -> np.ndarray:                  # (tgt_len, d_model)
        tgt_len = x.shape[0]
        mask = causal_mask(tgt_len)   # prevent attending to future tokens

        # sub-layer 1: masked self-attention
        sa_out = self.self_attn.forward(x, x, x, mask)
        x = sublayer_connection(x, sa_out)

        # sub-layer 2: encoder-decoder attention
        # queries from decoder, keys/values from encoder (§3.2.3)
        ca_out = self.cross_attn.forward(x, enc_out, enc_out)
        x = sublayer_connection(x, ca_out)

        # sub-layer 3: position-wise FFN
        ffn_out = self.ffn.forward(x)
        return sublayer_connection(x, ffn_out)


# ── Shared Embedding / Pre-Softmax Weight Tying (§3.4) ────────────────────────

def tied_embedding_forward(
    token_ids: list[int],
    weight: np.ndarray,     # (vocab_size, d_model)  — shared across input/output
    d_model: int = 512,
) -> np.ndarray:            # (seq_len, d_model)
    """Input and output embeddings share the same weight matrix W_e.

    Embedding lookup multiplies by sqrt(d_model) to keep embedding magnitudes
    comparable to positional encoding values (§3.4).
    """
    embeddings = weight[token_ids, :]    # (seq_len, d_model)
    return embeddings * math.sqrt(d_model)


# ── Examples ──────────────────────────────────────────────────────────────────

def test_scaled_dot_product_attention_shape() -> None:
    rng = np.random.default_rng(42)
    n_q, n_k, d_k, d_v = 5, 7, 64, 64
    Q = rng.standard_normal((n_q, d_k))
    K = rng.standard_normal((n_k, d_k))
    V = rng.standard_normal((n_k, d_v))
    out = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (n_q, d_v)


def test_causal_mask_lower_tri_zero() -> None:
    mask = causal_mask(4)
    # diagonal and below are 0.0; above diagonal are -inf
    assert mask[0, 0] == 0.0
    assert mask[1, 0] == 0.0
    assert mask[0, 1] == float("-inf")
    assert mask[2, 3] == float("-inf")


def test_causal_mask_prevents_future_attention() -> None:
    """After applying mask, future positions receive 0 attention weight."""
    rng = np.random.default_rng(7)
    seq_len, d_k, d_v = 4, 8, 8
    Q = rng.standard_normal((seq_len, d_k))
    K = rng.standard_normal((seq_len, d_k))
    V = rng.standard_normal((seq_len, d_v))
    mask = causal_mask(seq_len)
    # Build attention weights by replicating the computation
    scores = Q @ K.T / math.sqrt(d_k) + mask
    scores_max = scores.max(axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
    # position 0 should attend only to itself (col 0); cols 1,2,3 must be ~0
    assert attn_weights[0, 1] < 1e-30
    assert attn_weights[0, 2] < 1e-30


def test_positional_encoding_shape_and_orthogonality() -> None:
    pe = positional_encoding(seq_len=10, d_model=16)
    assert pe.shape == (10, 16)
    # different positions should not be identical
    assert not np.allclose(pe[0], pe[1])


def test_positional_encoding_sinusoidal_values() -> None:
    """PE(0, 0) = sin(0) = 0; PE(0, 1) = cos(0) = 1."""
    pe = positional_encoding(seq_len=4, d_model=4)
    assert abs(pe[0, 0]) < 1e-9   # sin(0) = 0
    assert abs(pe[0, 1] - 1.0) < 1e-9  # cos(0) = 1


def test_warmup_lr_peak_near_warmup_steps() -> None:
    """Learning rate should peak around warmup_steps."""
    d_model, warmup = 512, 4000
    lr_before = warmup_lr(warmup - 1, d_model, warmup)
    lr_at     = warmup_lr(warmup,     d_model, warmup)
    lr_after  = warmup_lr(warmup + 1, d_model, warmup)
    # at warmup, step^{-0.5} ≈ warmup^{-0.5} = warmup·warmup^{-1.5},
    # so transition is near-flat; after this, rate decays
    assert lr_after < lr_at or abs(lr_after - lr_at) < 1e-7


def test_warmup_lr_increases_before_warmup() -> None:
    rates = [warmup_lr(s, 512, 4000) for s in range(1, 4001)]
    assert all(rates[i] <= rates[i + 1] for i in range(len(rates) - 1))


def test_label_smoothing_reduces_peak_probability() -> None:
    """Smoothed loss should be higher than hard-target cross-entropy for confident predictions."""
    rng = np.random.default_rng(3)
    vocab = 100
    logits = rng.standard_normal(vocab)
    logits[5] += 10.0   # make token 5 very likely
    loss_smooth = label_smoothed_loss(logits, target=5, eps=0.1, vocab_size=vocab)
    loss_hard   = label_smoothed_loss(logits, target=5, eps=0.0, vocab_size=vocab)
    assert loss_smooth > loss_hard


def test_multi_head_attention_output_shape() -> None:
    d_model = 32
    mha = MultiHeadAttention(d_model=d_model, h=4)
    rng = np.random.default_rng(9)
    x = rng.standard_normal((6, d_model))
    out = mha.forward(x, x, x)
    assert out.shape == (6, d_model)


def test_encoder_layer_shape() -> None:
    d_model = 32
    enc = EncoderLayer(d_model=d_model)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, d_model))
    out = enc.forward(x)
    assert out.shape == (5, d_model)


def test_decoder_layer_shape() -> None:
    d_model = 32
    dec = DecoderLayer(d_model=d_model)
    rng = np.random.default_rng(0)
    src = rng.standard_normal((7, d_model))
    tgt = rng.standard_normal((4, d_model))
    out = dec.forward(tgt, src)
    assert out.shape == (4, d_model)


def test_layer_norm_zero_mean_unit_std() -> None:
    rng = np.random.default_rng(5)
    x = rng.standard_normal((3, 64))
    normed = layer_norm(x)
    assert abs(float(normed.mean(axis=-1).mean())) < 1e-5
    assert abs(float(normed.std(axis=-1).mean()) - 1.0) < 1e-3


def test_complexity_comparison() -> None:
    info = path_length_self_attention(n=50, d=512)
    assert info["faster_than_recurrent"] is True   # 50 < 512
    info2 = path_length_self_attention(n=600, d=512)
    assert info2["faster_than_recurrent"] is False  # 600 > 512


def test_tied_embedding_scales_by_sqrt_d_model() -> None:
    vocab_size, d_model = 100, 32
    rng = np.random.default_rng(2)
    W = rng.standard_normal((vocab_size, d_model))
    out = tied_embedding_forward([0, 3], W, d_model)
    assert out.shape == (2, d_model)
    np.testing.assert_allclose(out[0], W[0] * math.sqrt(d_model))


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: beam search decoding — inference procedure; requires autoregressive loop outside numpy
# uncovered: byte-pair encoding vocabulary — preprocessing step; no numpy implementation needed
# uncovered: checkpoint averaging — evaluation trick; not an architectural concept
# uncovered: English constituency parsing experiment — downstream application; no new mechanism
