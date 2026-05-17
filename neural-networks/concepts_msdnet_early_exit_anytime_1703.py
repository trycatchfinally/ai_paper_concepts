"""
Huang et al. (2017) — "Multi-Scale Dense Networks for Resource Efficient Image
Classification"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

import math
import numpy as np

# fmt: off  # preserve comment alignment throughout

# ── Two problem motivations (Section 4) ───────────────────────────────────────
# Problem 1: Early classifiers lack coarse-level features — solved by multi-scale
# Problem 2: Early classifiers interfere with later ones — solved by dense connectivity

# ── Multi-scale feature map update (Section 4.1, Figure 4) ───────────────────
# Each layer ℓ maintains features at S scales.
# x^s_ℓ = concat(h^s_ℓ(x^s_{ℓ-1}),  h̃^s_ℓ(x^{s-1}_{ℓ-1}))
#   h^s_ℓ  — regular conv on same-scale features   (horizontal connection)
#   h̃^s_ℓ  — strided conv on finer-scale features  (diagonal connection)

class FakeConv:
    """Simulates a convolution as a learned linear map for shape testing."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        self.stride = stride
        rng = np.random.default_rng(hash((in_ch, out_ch, stride)) % (2**31))
        self.W = rng.standard_normal((out_ch, in_ch)) * 0.1

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Simplified: treat spatial dims as flat; apply linear projection."""
        return np.tanh(self.W @ x)  # type: ignore[no-any-return]

def msdnet_layer(
    x_same_scale: np.ndarray,    # x^s_{ℓ-1}  — same-scale feature from previous layer
    x_finer_scale: np.ndarray | None,  # x^{s-1}_{ℓ-1} — finer (higher-res) feature; None for s=1
    h_same: FakeConv,            # regular conv h^s_ℓ (horizontal connection)
    h_strided: FakeConv | None,  # strided conv h̃^s_ℓ (diagonal connection); None for finest scale
) -> np.ndarray:
    """
    Compute x^s_ℓ for one scale at one layer (Figure 4 in paper).
    Fine-scale feature computed by strided conv on finer scale, then concatenated.
    Concatenation preserves all previous information — dense connectivity principle.
    """
    parts: list[np.ndarray] = [h_same(x_same_scale)]
    if h_strided is not None and x_finer_scale is not None:
        parts.append(h_strided(x_finer_scale))
    concat: np.ndarray = np.concatenate(parts)
    return concat


# ── Dense connectivity across layers (Section 4.1) ────────────────────────────
# Each classifier uses features from ALL previous layers at the coarsest scale:
#   classifier_k uses [x^S_1, x^S_2, ..., x^S_ℓ]
# This lets later classifiers bypass features optimised for short-term prediction.

def dense_feature_pool(coarse_features: list[np.ndarray]) -> np.ndarray:
    """
    Concatenate coarse-scale (scale S) features from all previous layers.
    This is what each classifier_k in MSDNet receives as input (Section 4.1).
    Dense connectivity means the gradient flow to the final classifier is
    never blocked by an intermediate classifier's objectives.
    """
    pooled: np.ndarray = np.concatenate(coarse_features)
    return pooled


# ── Intermediate classifier and confidence (Section 4.1) ─────────────────────
# Each classifier f_k: conv×2 → avg_pool → linear  (Appendix A detail)
# At test time, exit if max softmax probability exceeds threshold θ_k.

def fake_classifier(pooled_features: np.ndarray, n_classes: int,
                    seed: int = 0) -> np.ndarray:
    """Returns softmax class probabilities (stub for shape testing)."""
    rng = np.random.default_rng(seed)
    W   = rng.standard_normal((n_classes, len(pooled_features))) * 0.1
    logits: np.ndarray = W @ pooled_features
    exp_l  = np.exp(logits - float(logits.max()))
    probs: np.ndarray = exp_l / float(exp_l.sum())
    return probs

def confidence_exit(
    probs: np.ndarray,
    threshold: float,
) -> bool:
    """
    Exit at classifier k if max(softmax(f_k(x))) > θ_k  (Section 4.1).
    'Easy' inputs exit early; 'hard' inputs propagate through the full network.
    """
    return bool(float(probs.max()) > threshold)


# ── Budgeted batch classification (Section 3) ─────────────────────────────────
# Exit probability model (Section 4.1):
#   p(exit at k) = q_k = z (1 - q)^{k-1} q    (geometric exit model)
# Expected cost  = Σ_k q_k C_k ≤ B / |D_test|

def exit_probability(
    k: int,
    q: float,               # per-classifier exit probability
    z: float,               # normalisation constant
) -> float:
    """
    q_k = z (1 - q)^{k-1} q   (Section 4.1, budgeted batch)
    Models the fraction of test samples exiting at the k-th classifier.
    """
    return z * (1.0 - q) ** (k - 1) * q

def expected_cost(
    classifier_costs: list[float],   # C_k — FLOPs to reach classifier k
    q: float,
    z: float,
) -> float:
    """
    E[cost] = Σ_k q_k C_k   (Section 4.1)
    Must satisfy E[cost] ≤ B / |D_test| under the budget constraint.
    """
    return float(sum(
        exit_probability(k + 1, q, z) * c
        for k, c in enumerate(classifier_costs)
    ))

def find_q_for_budget(
    classifier_costs: list[float],
    budget_per_sample: float,
    q_values: list[float] | None = None,
) -> float:
    """
    Binary-search for largest q that keeps expected cost ≤ budget_per_sample.
    Lower q → fewer samples exit early → more computation used.
    """
    if q_values is None:
        q_values = [i / 100.0 for i in range(1, 100)]
    # Normalisation z ensures Σ q_k = 1
    K = len(classifier_costs)
    best_q = 0.0
    for q in reversed(q_values):
        z = 1.0 / sum((1.0 - q) ** k * q for k in range(K))  # normalise
        if expected_cost(classifier_costs, q, z) <= budget_per_sample:
            best_q = q
            break
    return best_q


# ── Anytime prediction (Section 3) ────────────────────────────────────────────
# Classifier cascade: output the most recent prediction whenever budget runs out.
# Training loss (Section 4.1):
#   L = (1/|D|) Σ_{(x,y)∈D} Σ_k w_k · CE(f_k(x), y)
# Setting w_k = 1 for all k works well empirically.

def multiscale_training_loss(
    all_classifier_probs: list[np.ndarray],  # softmax output of each classifier k
    true_label: int,
    weights: list[float] | None = None,
) -> float:
    """
    Weighted cross-entropy over all K classifiers (Section 4.1).
    Gradients flow to all classifiers simultaneously — this joint training is
    what allows features to be shared across budgets efficiently.
    """
    K = len(all_classifier_probs)
    w = weights if weights is not None else [1.0] * K
    total = 0.0
    for prob_k, w_k in zip(all_classifier_probs, w):
        # cross-entropy: -log p(true_label)
        p = float(np.clip(prob_k[true_label], 1e-12, 1.0))
        total += w_k * (-math.log(p))
    return total


# ── Network reduction: dropping scales (Section 4.1) ──────────────────────────
# After the first S-i+1 scales are sufficient, finer scales are dropped each block.
# Transition layer merges channels via 1×1 conv and halves channel count.

def transition_layer(
    fine_features: np.ndarray,    # fine-scale features to be merged down
    coarse_features: np.ndarray,  # coarse-scale features to receive merge
    merge_W: np.ndarray,          # 1×1 conv weights for the merged output
) -> np.ndarray:
    """
    Transition layer between blocks in reduced MSDNet (Section 4.1, Figure 9).
    Concatenates fine into coarse, then halves channels via 1×1 conv.
    """
    combined = np.concatenate([fine_features, coarse_features])
    return np.tanh(merge_W @ combined)  # type: ignore[no-any-return]


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_msdnet_layer_shape_no_finer() -> None:
    """First scale (s=1) has no diagonal connection, only horizontal."""
    d = 8
    x_same   = np.ones(d)
    h_same   = FakeConv(d, d)
    out      = msdnet_layer(x_same, None, h_same, None)
    assert out.shape == (d,)

def test_msdnet_layer_shape_with_finer() -> None:
    """Coarser scale concatenates same-scale and strided-from-finer."""
    d = 8
    x_same   = np.ones(d)
    x_finer  = np.ones(d * 2)
    h_same   = FakeConv(d, d)
    h_str    = FakeConv(d * 2, d)
    out      = msdnet_layer(x_same, x_finer, h_same, h_str)
    assert out.shape == (d + d,)

def test_dense_feature_pool_concat() -> None:
    """Dense pool concatenates all coarse features from layers 1..l."""
    feats = [np.ones(4) * float(i) for i in range(3)]
    pool  = dense_feature_pool(feats)
    assert pool.shape == (12,)
    assert list(pool[:4]) == [0.0, 0.0, 0.0, 0.0]

def test_confidence_exit_above_threshold() -> None:
    """Exit when max prob exceeds threshold."""
    probs = np.array([0.1, 0.8, 0.1])
    assert confidence_exit(probs, threshold=0.7) is True
    assert confidence_exit(probs, threshold=0.9) is False

def test_exit_probability_sums_to_one() -> None:
    """Σ q_k should equal 1 when z is the proper normaliser."""
    K = 5
    q = 0.3
    z = 1.0 / sum((1.0 - q) ** k * q for k in range(K))
    total = sum(exit_probability(k + 1, q, z) for k in range(K))
    assert abs(total - 1.0) < 1e-9

def test_expected_cost_lower_for_higher_q() -> None:
    """Higher q (more early exits) → lower expected cost."""
    costs = [1.0, 3.0, 9.0]
    q_low  = 0.1
    q_high = 0.5
    z_low  = 1.0 / sum((1.0 - q_low)  ** k * q_low  for k in range(3))
    z_high = 1.0 / sum((1.0 - q_high) ** k * q_high for k in range(3))
    assert expected_cost(costs, q_high, z_high) < expected_cost(costs, q_low, z_low)

def test_training_loss_lower_for_correct_classifier() -> None:
    """Correct prediction produces lower training loss."""
    true_label = 1
    good_probs = np.array([0.1, 0.8, 0.1])  # confident and correct
    bad_probs  = np.array([0.4, 0.2, 0.4])  # wrong
    loss_good  = multiscale_training_loss([good_probs], true_label)
    loss_bad   = multiscale_training_loss([bad_probs], true_label)
    assert loss_good < loss_bad


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: lazy evaluation / diagonal block grouping (Section 4.1) — implementation detail
# uncovered: full CNN architecture on CIFAR-10/100 and ImageNet (Section 5) — dataset-dependent
# uncovered: FractalNet and DenseNet-BC baseline comparisons (Sections 5.1-5.2) — experiment-level
# uncovered: DenseNet* modified growth-rate variant (Section 5.3) — architecture ablation
