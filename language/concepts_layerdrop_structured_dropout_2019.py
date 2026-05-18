"""
Fan, Grave, Joulin (2019) — "Reducing Transformer Depth on Demand with Structured Dropout"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import random
from dataclasses import dataclass
from typing import ClassVar

import numpy as np


# --- Core data structures ---

@dataclass
class TransformerLayer:
    """One layer of a Transformer stack: multi-head attention + FFN."""
    depth: int           # 0-indexed position in the stack (Fig. 1, Sec. 3.1)
    params: np.ndarray   # placeholder for layer weights


@dataclass
class TransformerStack:
    """Full N-layer Transformer that LayerDrop makes pruning-robust."""
    layers: list[TransformerLayer]

    @property
    def depth(self) -> int:
        return len(self.layers)


# --- LayerDrop training: randomly drop entire layers (Sec. 3.2.1) ---

def layerdrop_forward(
    stack: TransformerStack,
    x: np.ndarray,
    drop_rate: float,
) -> np.ndarray:
    """
    During training: each layer is independently dropped with probability drop_rate.

    This is "Random Structured Dropout" at the layer granularity.  Dropping a whole
    layer is equivalent to setting the mask M constant over all weights in that layer
    (Eq. in Sec. 3.2.1).  The residual connection means dropping a layer is a no-op
    for the forward pass — x passes through unchanged.
    """
    output = x
    for layer in stack.layers:
        if random.random() < drop_rate:
            # layer is dropped: residual identity pass-through
            continue
        # layer is active: apply layer transformation (stubbed)
        output = _apply_layer(output, layer)
    return output


def _apply_layer(x: np.ndarray, layer: TransformerLayer) -> np.ndarray:
    """Stub: multi-head attention + FFN + residual + layer norm."""
    return x  # identity placeholder


# --- Optimal drop rate relationship (Sec. 3.2.2) ---

def optimal_drop_rate(n_layers: int, target_layers: int) -> float:
    """
    Given N total layers and a desired pruned depth r, compute the LayerDrop rate p
    such that the expected active layers during training matches the pruned inference size.

        p = 1 - r / N      (Eq. in Sec. 3.2.2)

    Authors recommend p=0.2 generally; p=0.5 when targeting very small models.
    """
    return 1.0 - target_layers / n_layers


# --- Inference-time pruning strategies (Sec. 3.2.2) ---

def prune_every_other(stack: TransformerStack, keep_fraction: float) -> TransformerStack:
    """
    'Every Other' strategy: keep every k-th layer.  The simplest and surprisingly
    competitive strategy — dropping layers at evenly-spaced intervals.

    For keep_fraction=0.5 on an 8-layer model: keeps layers 0, 2, 4, 6.
    """
    step = max(1, round(1.0 / keep_fraction))
    kept = [layer for i, layer in enumerate(stack.layers) if i % step == 0]
    return TransformerStack(layers=kept)


def prune_search_on_valid(
    stack: TransformerStack,
    target_depth: int,
    valid_perplexities: dict[frozenset[int], float],
) -> TransformerStack:
    """
    'Search on Valid' strategy: exhaustively try layer subsets on validation data,
    pick the best-performing combination.

    valid_perplexities maps a frozenset of layer indices → validation metric.
    Computationally expensive and can overfit to validation set.
    """
    best_subset: frozenset[int] = frozenset()
    best_score = float("inf")
    for layer_set, score in valid_perplexities.items():
        if len(layer_set) == target_depth and score < best_score:
            best_score = score
            best_subset = layer_set
    kept = [layer for layer in stack.layers if layer.depth in best_subset]
    return TransformerStack(layers=kept)


# --- Structured dropout comparison (Sec. 6 ablation) ---

def drop_heads_structured(
    attn_heads: np.ndarray,   # shape: (n_heads, seq_len, seq_len)
    drop_rate: float,
) -> np.ndarray:
    """
    Drop entire attention heads (one form of structured dropout).
    Does NOT reduce runtime because heads are computed in parallel.
    Paper finds this underperforms layer dropping (Fig. 4 left).
    """
    n_heads: int = attn_heads.shape[0]
    mask: np.ndarray = np.random.binomial(1, 1 - drop_rate, size=n_heads)
    return attn_heads * mask[:, None, None]  # type: ignore[no-any-return]


def drop_layers_structured(
    layer_outputs: list[np.ndarray],
    drop_rate: float,
) -> list[np.ndarray]:
    """
    Drop entire layers: the structured group that reduces actual runtime.
    LayerDrop focuses here because it enables efficient shallow inference.
    """
    return [
        out for out in layer_outputs
        if random.random() >= drop_rate
    ]


# --- Layer importance (Fig. 5 analysis) ---

def layer_sensitivity(
    stack: TransformerStack,
    eval_fn: object,         # callable: TransformerStack -> float (perplexity)
    n_trials: int = 20,
) -> dict[int, float]:
    """
    Estimate how important each layer is by measuring average perplexity when
    that layer is absent, across random 8-layer subsets.

    Input and output layers are most important (Fig. 5): they connect to the
    vocabulary embedding and prediction head.  Middle layers are more substitutable.
    """
    sensitivity: dict[int, float] = {}
    for target_depth in range(stack.depth):
        scores: list[float] = []
        for _ in range(n_trials):
            # random 8-layer subset excluding target_depth
            candidates = [l for l in stack.layers if l.depth != target_depth]
            subset_layers = random.sample(candidates, min(8, len(candidates)))
            pruned = TransformerStack(layers=sorted(subset_layers, key=lambda l: l.depth))
            # eval_fn is stubbed — in practice calls forward + perplexity
            scores.append(0.0)  # placeholder
        sensitivity[target_depth] = float(np.mean(scores))
    return sensitivity


# --- Training speed benefit (Appendix A.3) ---

def expected_active_layers(n_layers: int, drop_rate: float) -> float:
    """
    Expected number of layers active in a forward pass during training.
    At drop_rate=0.5, roughly half the layers are skipped → ~2x training speedup.
    """
    return n_layers * (1.0 - drop_rate)


# --- Tests ---

def test_example_optimal_drop_rate() -> None:
    """p = 1 - r/N: 16-layer model targeting 8 layers → p = 0.5."""
    p = optimal_drop_rate(n_layers=16, target_layers=8)
    assert abs(p - 0.5) < 1e-9


def test_example_prune_every_other() -> None:
    """Every-other prunes a 16-layer stack to 8 layers."""
    layers = [TransformerLayer(depth=i, params=np.zeros(1)) for i in range(16)]
    stack = TransformerStack(layers=layers)
    pruned = prune_every_other(stack, keep_fraction=0.5)
    assert len(pruned.layers) == 8
    assert pruned.layers[0].depth == 0
    assert pruned.layers[1].depth == 2


def test_example_expected_active_layers() -> None:
    """With drop_rate=0.2 on 16 layers, expect 12.8 layers active on average."""
    expected = expected_active_layers(n_layers=16, drop_rate=0.2)
    assert abs(expected - 12.8) < 1e-9


def test_example_layerdrop_forward_shape() -> None:
    """Output shape matches input shape regardless of which layers are dropped."""
    layers = [TransformerLayer(depth=i, params=np.zeros(1)) for i in range(6)]
    stack = TransformerStack(layers=layers)
    x = np.zeros((8, 512))  # batch_size=8, hidden_dim=512
    out = layerdrop_forward(stack, x, drop_rate=0.2)
    assert out.shape == x.shape


# uncovered: data-driven pruning — learns per-layer drop rates via softmax over activation magnitudes; code would obscure the key insight
# uncovered: DistilBERT comparison — empirical benchmark, not an algorithmic idea
# uncovered: BLEU/ROUGE/PPL experimental results — evaluation details, not mechanism
