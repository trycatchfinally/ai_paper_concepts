"""
Bengio et al. (2015) — "Conditional Computation in Neural Networks for Faster Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

import math
import numpy as np

# fmt: off  # preserve comment alignment throughout

# ── Sigmoid-Bernoulli policy (Section 2, Eq. 1) ───────────────────────────────
# Each layer l has its own policy parameterised by (Z^(l), d^(l)).
# σ_i = sigm(Z^(l) h_{l-1} + d^(l))  — participation probabilities per unit

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))  # type: ignore[no-any-return]

def sample_bernoulli_mask(probs: np.ndarray) -> np.ndarray:
    # u ~ Ber(σ)  — binary mask; 1 = unit active, 0 = unit skipped
    return (np.random.rand(*probs.shape) < probs).astype(float)

def policy_probs(h_prev: np.ndarray, Z: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Compute per-unit participation probabilities σ from previous-layer activations."""
    # σ_i = sigm(Z h_{l-1} + d)  (Eq. 1 in paper)
    logits: np.ndarray = h_prev @ Z.T + d
    return sigmoid(logits)


# ── Block-activation extension (Section 3.4) ──────────────────────────────────
# Instead of masking individual units, each action covers a contiguous block of
# blocksize units — reduces the action space and enables efficient sparse matmul.

def block_expand_mask(unit_mask: np.ndarray, blocksize: int) -> np.ndarray:
    """Repeat each scalar action blocksize times → per-unit mask for a block layer."""
    # M_O: binary block mask; each block's value is shared across blocksize units
    return np.repeat(unit_mask, blocksize)

def masked_hidden(W: np.ndarray, h_prev: np.ndarray,
                  mask_input: np.ndarray, mask_output: np.ndarray,
                  b: np.ndarray) -> np.ndarray:
    """
    h_l = f(W (h_{l-1} ⊗ M_H) + b) ⊗ M_O   (Section 3.4, Algorithm 1 line 9)
    Only multiply columns of W where M_H=1 and zero out rows where M_O=0 — this
    is the sparse matmul that yields the 3–6× CPU speed-up reported in Table 2.
    """
    masked_input = h_prev * mask_input             # element-wise: M_H applied
    pre_act: np.ndarray = masked_input @ W.T + b
    result: np.ndarray = np.tanh(pre_act) * mask_output
    return result


# ── REINFORCE policy gradient (Section 3, Eq. 2; Appendix B) ──────────────────
# Policy parameters θ_π are updated with the likelihood-ratio / log-prob trick.
# Gradient ∝ C(x) · ∇_{θ_l} log p_l   where C(x) is the network's total cost.

def reinforce_policy_gradient(
    costs: np.ndarray,          # C(x_i) for each example in the mini-batch
    log_probs: np.ndarray,      # log p_l(u_l | s_l)  — policy log-probs
    lr_policy: float,           # α_π  — policy learning rate
) -> np.ndarray:
    """
    Empirical REINFORCE update (Eq. 2, mini-batch form).
    The gradient is: (1/m_b) Σ_i C(x_i) ∇ log p_l
    Returned as a scalar sensitivity for illustration purposes.
    """
    m_b = float(len(costs))
    grad: np.ndarray = -(costs / m_b) @ log_probs
    return grad


# ── Sparsity and diversity regularisation (Section 3.2) ───────────────────────
# Three auxiliary loss terms added to the cross-entropy objective:
#   L_b  — pushes E[σ_i] = τ  (target sparsity, batch-level expectation)
#   L_e  — pushes σ_i ≈ τ per example
#   L_v  — maximises variance of σ_i across data → encourages input-dependent routing

def sparsity_loss_batch(sigma: np.ndarray, tau: float) -> float:
    """
    L_b = Σ_i (E_x[σ_i] - τ)²  (Section 3.2)
    Estimated over mini-batch; pushes average activation rate toward τ.
    """
    mean_sigma = sigma.mean(axis=0)          # average over examples, shape (k,)
    return float(np.sum((mean_sigma - tau) ** 2))

def sparsity_loss_example(sigma: np.ndarray, tau: float) -> float:
    """
    L_e = Σ_x Σ_i (σ_i(x) - τ)²  (Section 3.2)
    Per-example version: pushes each activation toward τ.
    """
    return float(np.sum((sigma - tau) ** 2))

def diversity_loss(sigma: np.ndarray) -> float:
    """
    L_v = -Σ_i Var_x[σ_i(x)]  (Section 3.2)
    Maximise variance of each unit's activation across examples →
    units activate for some inputs but not others (specialisation).
    Negated so minimising the total loss maximises diversity.
    """
    var_per_unit = float(np.sum(sigma.var(axis=0)))
    return -var_per_unit

def total_regularised_loss(
    cross_entropy: float,
    sigma: np.ndarray,
    tau: float,
    lambda_s: float,
    lambda_v: float,
    theta_nn: np.ndarray,
    theta_pi: np.ndarray,
    lambda_l2: float,
) -> float:
    """
    Full objective (Section 3.3):
      L = CE + λ_s(L_b + L_e) + λ_v L_v + λ_L2(‖Θ_NN‖² + ‖Θ_π‖²)
    λ_s controls speed/accuracy trade-off (Fig. 5a), λ_v promotes specialisation.
    """
    l_b   = sparsity_loss_batch(sigma, tau)
    l_e   = sparsity_loss_example(sigma, tau)
    l_v   = diversity_loss(sigma)
    l2_nn = float(np.sum(theta_nn ** 2))
    l2_pi = float(np.sum(theta_pi ** 2))
    return (cross_entropy
            + lambda_s * (l_b + l_e)
            + lambda_v * l_v
            + lambda_l2 * (l2_nn + l2_pi))


# ── Full condnet forward pass (Appendix A, Algorithm 1) ───────────────────────

def condnet_forward(
    x: np.ndarray,
    weights: list[np.ndarray],       # W^(l) for each hidden layer
    biases: list[np.ndarray],        # b^(l)
    policy_weights: list[np.ndarray],# Z^(l) (policy weight matrices)
    policy_biases: list[np.ndarray], # d^(l)
    blocksize: int = 1,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Single-input condnet forward pass (Algorithm 1 in the paper).
    Returns final hidden activation and per-layer masks for later REINFORCE update.
    """
    h = x
    masks: list[np.ndarray] = []
    for W, b, Z, d in zip(weights, biases, policy_weights, policy_biases):
        probs    = policy_probs(h, Z, d)        # σ = π(u|s=h)
        unit_u   = sample_bernoulli_mask(probs) # u ~ Ber(σ)
        if blocksize > 1:
            unit_u = block_expand_mask(unit_u, blocksize)
        masks.append(unit_u)
        prev_mask = masks[-2] if len(masks) >= 2 else np.ones_like(h)
        h = masked_hidden(W, h, prev_mask, unit_u, b)
    return h, masks


# ── Speedup computation (experiment metric, Table 2) ──────────────────────────

def compute_speedup(sparsity_rate: float) -> float:
    """
    Theoretical speedup from block sparsity when sparsity_rate fraction of
    blocks are active.  Dense FLOPs ∝ 1; sparse ∝ sparsity_rate².
    In practice (Table 2) 1/16 target τ achieves 3–6× CPU speedup.
    """
    dense_ops  = 1.0
    sparse_ops = sparsity_rate ** 2      # input × output both masked
    return dense_ops / sparse_ops


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_policy_output_range() -> None:
    """σ_i ∈ [0, 1]  (Eq. 1, Section 2)."""
    rng = np.random.default_rng(0)
    h_prev = rng.standard_normal(16)
    Z      = rng.standard_normal((8, 16))
    d      = rng.standard_normal(8)
    probs  = policy_probs(h_prev, Z, d)
    assert probs.shape == (8,)
    assert float(probs.min()) >= 0.0
    assert float(probs.max()) <= 1.0

def test_bernoulli_mask_binary() -> None:
    """Mask values are exactly 0 or 1."""
    rng   = np.random.default_rng(1)
    probs = rng.uniform(0, 1, size=32)
    mask  = sample_bernoulli_mask(probs)
    assert set(mask.astype(int)).issubset({0, 1})

def test_block_expand_mask() -> None:
    """Each block action repeated blocksize times (Section 3.4)."""
    unit_mask = np.array([1.0, 0.0, 1.0])
    expanded  = block_expand_mask(unit_mask, blocksize=2)
    assert list(expanded) == [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]

def test_sparsity_loss_at_target() -> None:
    """L_b and L_e are zero when all σ_i already equal τ."""
    tau   = 0.25
    sigma = np.full((10, 8), tau)
    assert abs(sparsity_loss_batch(sigma, tau)) < 1e-9
    assert abs(sparsity_loss_example(sigma, tau)) < 1e-9

def test_diversity_loss_maximised_by_variance() -> None:
    """L_v is more negative (better) for high-variance activations."""
    low_var  = np.array([[0.5, 0.5], [0.5, 0.5]])    # no variance → L_v = 0
    high_var = np.array([[0.0, 1.0], [1.0, 0.0]])    # max variance → L_v < 0
    assert diversity_loss(high_var) < diversity_loss(low_var)

def test_speedup_inversely_with_sparsity() -> None:
    """Lower active fraction → higher speedup (Table 2 intuition)."""
    assert compute_speedup(0.0625) > compute_speedup(0.25)

def test_condnet_forward_shape() -> None:
    """Forward pass returns a vector and one mask per layer."""
    rng  = np.random.default_rng(2)
    dims = [8, 16, 16, 4]
    Ws   = [rng.standard_normal((dims[i+1], dims[i])) for i in range(3)]
    bs   = [rng.standard_normal(dims[i+1]) for i in range(3)]
    # Policy Z^(l) maps from h_{l-1} (dim_in = dims[i]) to dims[i+1] units (same as layer)
    Zs   = [rng.standard_normal((dims[i+1], dims[i])) for i in range(3)]
    ds   = [rng.standard_normal(dims[i+1]) for i in range(3)]
    x    = rng.standard_normal(8)
    h, masks = condnet_forward(x, Ws, bs, Zs, ds, blocksize=1)
    assert h.shape == (4,)
    assert len(masks) == 3


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Hessian-free / R-op vector-Jacobian trick (Section 3.1) — requires
#   actual autodiff framework; numpy cannot express this efficiently
# uncovered: GPU/CPU sparse-matmul timing measurements (Section 4.1) — hardware benchmarks
# uncovered: CIFAR-10 / SVHN full training loop (Section 4.2-4.3) — dataset-dependent
