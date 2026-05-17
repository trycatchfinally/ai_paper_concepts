"""
Eigen, Ranzato, Sutskever (2013) — "Learning Factored Representations in a Deep Mixture of Experts"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import numpy as np
from typing import NamedTuple


# ── Core MoE: single-layer Mixture of Experts ─────────────────────────────────

class MoELayer(NamedTuple):
    """Single-layer Mixture of Experts (§2, Eqn. 1).

    N expert networks f_i, each mapping input x to C-class outputs.
    A gating network g(x) produces a distribution over the N experts.
    Final output = weighted sum: sum_i g_i(x) * f_i(x).
    """
    n_experts: int    # N — number of experts
    n_classes: int    # C — number of output classes
    hidden:    int    # hidden units per expert


def gating_network(x: np.ndarray, W_gate: np.ndarray, b_gate: np.ndarray) -> np.ndarray:
    """Compute softmax gating weights g(x) over N experts (§2).

    g(x) = softmax(W_gate @ x + b_gate)
    Returns shape (N,) — a probability distribution over experts.
    """
    logits: np.ndarray = W_gate @ x + b_gate          # (N,)
    exp_logits: np.ndarray = np.exp(logits - float(np.max(logits)))  # numerical stability
    return exp_logits / float(np.sum(exp_logits))


def expert_output(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Single expert network f_i with one linear+ReLU layer (§4.1).

    f_i(x) = max(0, W @ x + b)  — rectified linear unit
    """
    return np.maximum(0.0, W @ x + b)  # type: ignore[no-any-return]


def moe_forward(
    x: np.ndarray,
    gate_params: tuple[np.ndarray, np.ndarray],
    expert_params: list[tuple[np.ndarray, np.ndarray]],
    W3: np.ndarray,
    b3: np.ndarray,
) -> np.ndarray:
    """Single-layer MoE forward pass (§2, Eqn. 1).

    Output z = sum_i g_i(x) * f_i(x), then final linear f3.
    """
    W_gate, b_gate = gate_params
    g: np.ndarray = gating_network(x, W_gate, b_gate)  # (N,)

    # Mixture: weighted sum of expert hidden representations
    z1 = np.zeros(expert_params[0][0].shape[0])        # (hidden,)
    for i, (W, b) in enumerate(expert_params):
        z1 = z1 + g[i] * expert_output(x, W, b)

    return W3 @ z1 + b3  # type: ignore[no-any-return]


# ── Deep MoE: stacked gating+expert sets ──────────────────────────────────────

def dmoe_forward(
    x: np.ndarray,
    gate1_params: tuple[np.ndarray, np.ndarray],
    experts1_params: list[tuple[np.ndarray, np.ndarray]],
    gate2_params: tuple[np.ndarray, np.ndarray],
    experts2_params: list[tuple[np.ndarray, np.ndarray]],
    W3: np.ndarray,
    b3: np.ndarray,
) -> np.ndarray:
    """Deep Mixture of Experts (DMoE) with two mixture layers (§3, Fig. 1b).

    Layer 1 mixes N experts → z1.
    Layer 2 mixes M experts conditioned on z1 → z2.
    Final output from a third linear layer.

    Number of effective expert combinations = N × M (exponential growth, §1).
    """
    # Layer 1: g1(x) mixes first-layer experts
    W_g1, b_g1 = gate1_params
    g1: np.ndarray = gating_network(x, W_g1, b_g1)    # shape (N,)
    z1 = np.zeros(experts1_params[0][0].shape[0])
    for i, (W, b) in enumerate(experts1_params):
        z1 = z1 + g1[i] * expert_output(x, W, b)

    # Layer 2: g2(z1) mixes second-layer experts conditioned on z1
    W_g2, b_g2 = gate2_params
    g2: np.ndarray = gating_network(z1, W_g2, b_g2)   # shape (M,)
    z2 = np.zeros(experts2_params[0][0].shape[0])
    for j, (W, b) in enumerate(experts2_params):
        z2 = z2 + g2[j] * expert_output(z1, W, b)

    return W3 @ z2 + b3  # type: ignore[no-any-return]


# ── Balancing constraint: prevent expert collapse ─────────────────────────────

def apply_balance_constraint(
    g: np.ndarray,
    running_totals: np.ndarray,
    margin: float,
) -> np.ndarray:
    """Enforce balanced gating assignments during training (§3).

    Problem: without constraints, early winners dominate → degenerate minimum.
    Solution: zero out g_i if G_i(t) - G_bar(t) > margin, then renormalize.

    G_i(t) = cumulative assignment to expert i up to step t.
    G_bar(t) = mean of G_i(t) across all experts.
    """
    G_bar = float(np.mean(running_totals))
    masked = g.copy()
    for i in range(len(g)):
        if float(running_totals[i]) - G_bar > margin:
            masked[i] = 0.0                             # zero out overused expert
    total = float(np.sum(masked))
    if total > 0.0:
        masked = masked / total
    return masked  # renormalize remaining weights


def test_balance_constraint_suppresses_dominant_expert() -> None:
    """Overused expert should be zeroed and remaining weights renormalized."""
    g = np.array([0.7, 0.2, 0.1])
    # Expert 0 has accumulated far more than the mean
    running_totals = np.array([100.0, 30.0, 30.0])    # expert 0 far above mean
    margin = 20.0
    result = apply_balance_constraint(g, running_totals, margin)
    # Expert 0 should be zeroed (100 - 53.3 > 20)
    assert result[0] == 0.0, "over-used expert should be zeroed"
    assert abs(float(np.sum(result)) - 1.0) < 1e-9, "weights must still sum to 1"


def test_balance_constraint_leaves_balanced_unchanged() -> None:
    """When all experts have equal totals, no suppression should occur."""
    g = np.array([0.5, 0.3, 0.2])
    running_totals = np.array([50.0, 50.0, 50.0])     # perfectly balanced
    margin = 10.0
    result = apply_balance_constraint(g, running_totals, margin)
    assert np.allclose(result, g / float(np.sum(g))), "balanced experts unchanged"


# ── Factored representations: what each layer learns ──────────────────────────

def gating_specialization_demo() -> None:
    """Illustrate the where/what factorization found in §5.1 (Jittered MNIST).

    Layer 1 experts specialize by LOCATION (where the digit appears).
    Layer 2 experts specialize by CLASS (what digit class it is).
    This factorization arises automatically — not imposed by architecture.
    """
    # Simulated mean gating outputs: rows=experts, cols=translations or classes
    # Layer 1: high gating weight for specific translation, uniform over classes
    layer1_by_translation = np.array([
        [0.9, 0.1, 0.1, 0.1],   # expert 0 → top-left translation
        [0.1, 0.9, 0.1, 0.1],   # expert 1 → top-right translation
        [0.1, 0.1, 0.9, 0.1],   # expert 2 → bottom-left translation
        [0.1, 0.1, 0.1, 0.9],   # expert 3 → bottom-right translation
    ])
    # Layer 2: uniform over translations, high gating for specific class
    layer2_by_class = np.array([
        [0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # expert 0 → class 0
        [0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # expert 1 → class 1
        [0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # expert 2 → class 2
        [0.1, 0.1, 0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],  # expert 3 → class 3
    ])

    # Verify layer 1 is informative about translation, not class
    row_var_l1 = float(np.var(layer1_by_translation, axis=1).mean())
    assert row_var_l1 > 0.1, "layer 1 should be selective by translation"

    # Verify layer 2 is informative about class (variance lower for 10-class case)
    row_var_l2 = float(np.var(layer2_by_class, axis=1).mean())
    assert row_var_l2 > 0.04, "layer 2 should be selective by class"


def test_gating_specialization_demo() -> None:
    gating_specialization_demo()


# ── Effective expert count grows exponentially ────────────────────────────────

def effective_expert_count(n_layers: int, experts_per_layer: int) -> int:
    """Number of distinct expert combinations for a DMoE (§1, §3).

    With N experts per layer and L layers: N^L combinations.
    Key insight: each input traverses a unique path = its own effective expert.
    """
    return int(experts_per_layer ** n_layers)


def test_effective_expert_count() -> None:
    # 4 experts × 4 experts = 16 effective combinations (matching §4.2 setup)
    assert effective_expert_count(n_layers=2, experts_per_layer=4) == 16
    # 4 experts at layer 1 + 16 at layer 2 = 4×16 = 64 paths
    assert effective_expert_count(n_layers=1, experts_per_layer=4) == 4


# ── Product of Experts (PoE) contrast ─────────────────────────────────────────

def product_of_experts_log_prob(
    log_probs: list[np.ndarray],
) -> np.ndarray:
    """Product of Experts (§2, contrast with MoE).

    PoE combines log probabilities: log p(c|x) = sum_i log p_i(c|x).
    MoE mixes linearly in probability space; PoE multiplies in probability space.
    """
    result = np.zeros_like(log_probs[0])
    for lp in log_probs:
        result = result + lp                           # sum of logs = product of probs
    return result


def test_mixture_vs_product() -> None:
    """MoE is a convex combination; PoE is a geometric mean (up to normalisation)."""
    p1 = np.array([0.7, 0.3])
    p2 = np.array([0.4, 0.6])
    g = np.array([0.5, 0.5])

    # MoE: linear mixture
    moe = g[0] * p1 + g[1] * p2
    assert abs(float(np.sum(moe)) - 1.0) < 1e-9

    # PoE: product (renormalized)
    poe_unnorm = p1 * p2
    poe = poe_unnorm / float(np.sum(poe_unnorm))
    assert abs(float(np.sum(poe)) - 1.0) < 1e-9

    # They differ for non-identical distributions
    assert not np.allclose(moe, poe)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SGD training loop with constraint / fine-tuning phase — requires
#            full MNIST data pipeline; structural concept captured above
# uncovered: gating network two-layer architecture details — minor implementation
#            detail, not a conceptual contribution
# uncovered: speech monophone experiment (§4.2, §5.2) — same architecture,
#            different domain; no new concepts beyond §4.1
