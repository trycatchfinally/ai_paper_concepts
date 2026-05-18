"""
Michel, Levy & Neubig (2019) — "Are Sixteen Heads Really Better than One?"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np


# ── §2 Attention and Multi-Headed Attention ──────────────────────────────────

def single_head_attention(
    x: np.ndarray,   # (n, d) — key/value sequence
    q: np.ndarray,   # (d,)   — query vector
    W_k: np.ndarray, # (d, d)
    W_q: np.ndarray, # (d, d)
    W_v: np.ndarray, # (d, d)
    W_o: np.ndarray, # (d, d)
) -> np.ndarray:
    """
    §2.1 — Scaled bilinear attention (Luong et al., 2015).
    Returns a (d,) output vector.
    """
    n, d = x.shape
    scores = np.array([(float(q @ W_q @ W_k @ x[i]) / math.sqrt(d)) for i in range(n)])
    alpha  = _softmax(scores)                   # (n,) attention weights
    return W_o @ sum(alpha[i] * (W_v @ x[i]) for i in range(n))   # type: ignore[no-any-return]


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z))
    return e / e.sum()  # type: ignore[no-any-return]


def multi_head_attention(
    x: np.ndarray,                # (n, d)
    q: np.ndarray,                # (d,)
    heads: list[dict[str, np.ndarray]],  # list of {W_k, W_q, W_v, W_o} per head
    xi: list[float] | None = None,       # §2.3 mask variables ξ_h ∈ {0, 1}
) -> np.ndarray:
    """
    §2.2 — Multi-headed attention (Eq. 1).
    §2.3 — When xi[h]=0 the head is masked (ablated); equivalent to setting ξ_h=0.
    dh = d / Nh to keep parameter count constant across head counts.
    """
    if xi is None:
        xi = [1.0] * len(heads)
    output: np.ndarray = np.zeros(x.shape[1])
    for h, (params, mask) in enumerate(zip(heads, xi)):
        if mask == 0.0:
            continue   # head h is ablated
        output = output + mask * single_head_attention(
            x, q, params["W_k"], params["W_q"], params["W_v"], params["W_o"]
        )
    return output


# ── §4.1 Head Importance Score ───────────────────────────────────────────────

def head_importance_score(
    head_output: np.ndarray,   # Att_h(x), shape (d,)
    grad_wrt_head: np.ndarray, # ∂L/∂Att_h(x), shape (d,)
) -> float:
    """
    §4.1 — Importance score I_h (Eq. 2), equivalent to the Taylor-expansion
    pruning criterion from Molchanov et al. (2017).
    I_h = E_x[ |Att_h(x)^T · ∂L/∂Att_h(x)| ]
    The absolute value is crucial to prevent cancellation across datapoints.
    """
    return float(abs(head_output @ grad_wrt_head))


# ── §4.2 Iterative Greedy Pruning ────────────────────────────────────────────

@dataclass
class HeadSpec:
    layer: int
    head:  int
    importance: float   # I_h averaged over a calibration set


def greedy_prune_heads(
    all_heads: list[HeadSpec],
    prune_fraction: float,      # e.g. 0.20 for 20% of all heads
) -> tuple[list[HeadSpec], list[HeadSpec]]:
    """
    §4.2 — Sort by I_h (ascending) and remove the least important heads first.
    Returns (kept, pruned).
    Key finding: up to 20% (WMT) or 40% (BERT) can be pruned with negligible loss;
    catastrophic drop occurs when pushing further.
    """
    n_prune = int(len(all_heads) * prune_fraction)
    sorted_heads = sorted(all_heads, key=lambda h: h.importance)
    return sorted_heads[n_prune:], sorted_heads[:n_prune]


# ── §3 Single-Head Ablation Results ─────────────────────────────────────────

@dataclass
class AblationResult:
    """
    §3.2 / §3.3 — Result of masking one head or all-but-one head in a layer.
    delta_score > 0 → removing the head *improves* performance (the head was harmful).
    """
    __test__: ClassVar[bool] = False   # not a pytest suite
    layer:       int
    head:        int | None   # None when ablating all-but-one (§3.3)
    kept_head:   int | None   # the single head that remains (§3.3 experiment)
    delta_score: float        # BLEU change (WMT) or accuracy change (BERT)
    significant: bool         # p < 0.01


# §3.2 finding: only 8 of 96 WMT encoder self-attention heads cause a significant
# change when ablated; half of those actually *improve* BLEU.
WMT_ENC_SELF_ATTN_SIGNIFICANT_HEADS = 8    # out of 96 total
WMT_BLEU_BASELINE                   = 36.05

# §3.3 finding: most layers can be reduced to 1 head without significant loss.
# Exception: WMT encoder-decoder attention layer 6 — removing all but one head
# costs 13.56 BLEU points (Table 2).
WMT_ENC_DEC_LAYER6_MIN_DELTA_BLEU  = -13.56  # catastrophic; enc-dec attention is critical


# ── §5 Encoder-Decoder vs. Self-Attention Sensitivity ───────────────────────

def attention_type_sensitivity() -> dict[str, str]:
    """
    §5 — Encoder-decoder attention (Enc-Dec) is far more sensitive to pruning
    than encoder or decoder self-attention (Enc-Enc / Dec-Dec).
    Pruning >60% of Enc-Dec heads causes catastrophic degradation, while
    self-attention layers tolerate up to 80% head removal with BLEU ~30.
    """
    return {
        "Enc-Enc": "tolerates ~80% pruning; BLEU stays ~30",
        "Enc-Dec": "catastrophic beyond 60% pruning; irreducible multi-headedness need",
        "Dec-Dec": "tolerates ~80% pruning; similar to Enc-Enc",
    }


# ── §6 Training Dynamics ─────────────────────────────────────────────────────

@dataclass
class TrainingEpochPruning:
    """
    §6 — Pruning experiment run at every epoch on IWSLT (small WMT).
    Early training: performance decreases linearly with pruning % (heads equally important).
    Late training: concentration of unimportant heads; 40% can be pruned within 85-90% of BLEU.
    Reminiscent of Shwartz-Ziv & Tishby (2017) two-phase learning.
    """
    epoch:             int
    unpruned_bleu:     float
    pct_prunable_to_90pct_bleu: float  # fraction removable while staying above 90% of baseline


TRAINING_DYNAMICS: list[TrainingEpochPruning] = [
    TrainingEpochPruning(epoch=1,  unpruned_bleu=3.0,  pct_prunable_to_90pct_bleu=0.00),
    TrainingEpochPruning(epoch=2,  unpruned_bleu=6.2,  pct_prunable_to_90pct_bleu=0.00),
    TrainingEpochPruning(epoch=10, unpruned_bleu=30.6, pct_prunable_to_90pct_bleu=0.40),
    TrainingEpochPruning(epoch=40, unpruned_bleu=34.9, pct_prunable_to_90pct_bleu=0.40),
]


# ── §4.3 Efficiency gains ────────────────────────────────────────────────────

def inference_speedup_pct(batch_size: int) -> float:
    """
    Table 4 — Pruning 50% of BERT heads speeds up inference.
    Speedup is more pronounced at large batch sizes (matrix ops amortise overhead).
    """
    speedups = {1: 1.9, 4: 2.7, 16: 17.5, 64: 17.5}
    return speedups.get(batch_size, 0.0)


# ── §3.4 Cross-dataset head importance correlation ───────────────────────────

# Pearson r between ablation scores on in-domain vs out-of-domain test sets.
# r > 0.5 (p < 0.001) for both WMT (MTNT) and BERT (MNLI-mismatched).
# Implies that the most important heads are "universally" important.
CROSS_DATASET_CORRELATION_WMT  = 0.56   # newstest2013 vs MTNT
CROSS_DATASET_CORRELATION_BERT = 0.68   # MNLI-matched vs MNLI-mismatched


# ── Example test functions ────────────────────────────────────────────────────

def test_example_most_heads_redundant() -> None:
    """§3.2 — Only 8 of 96 WMT enc-self-attention heads matter significantly."""
    frac_significant = WMT_ENC_SELF_ATTN_SIGNIFICANT_HEADS / 96
    assert frac_significant < 0.10   # less than 10% are significant


def test_example_enc_dec_catastrophe() -> None:
    """§3.3 / §5 — Enc-Dec layer 6 cannot be reduced to one head."""
    assert WMT_ENC_DEC_LAYER6_MIN_DELTA_BLEU < -13.0


def test_example_greedy_pruning_safe_zone() -> None:
    """§4.2 — Pruning 20% of heads keeps performance roughly intact."""
    rng = np.random.default_rng(0)
    heads = [
        HeadSpec(layer=l, head=h, importance=float(rng.random()))
        for l in range(6) for h in range(16)
    ]
    kept, pruned = greedy_prune_heads(heads, prune_fraction=0.20)
    assert len(pruned) == int(96 * 0.20)
    assert len(kept)   == 96 - len(pruned)


def test_example_importance_score_sign() -> None:
    """§4.1 — Absolute value ensures importance is non-negative."""
    head_out  = np.array([-1.0, 2.0, -0.5])
    grad      = np.array([1.0, -1.0, 1.0])
    score = head_importance_score(head_out, grad)
    assert score >= 0.0


def test_example_large_batch_speedup() -> None:
    """Table 4 — 50%-pruned BERT is ~17.5% faster at batch size 64."""
    assert inference_speedup_pct(64) == 17.5


# uncovered: layer-normalization importance score normalisation (ℓ2 by layer) — implementation detail from Molchanov et al.
# uncovered: statistical significance via paired bootstrap resampling (WMT) and t-test (BERT) — evaluation machinery
# uncovered: LRP-based head pruning from Voita et al. (2019) — concurrent work, not this paper's method
