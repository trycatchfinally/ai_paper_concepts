"""
Shazeer et al. (2017) — "Outrageously Large Neural Networks: The Sparsely-Gated
Mixture-of-Experts Layer"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

import math
import numpy as np

# fmt: off  # preserve comment alignment throughout

# ── MoE layer output (Section 2, Eq. 1) ───────────────────────────────────────
# y = Σ_{i=1}^{n} G(x)_i · E_i(x)
# Only experts with G(x)_i ≠ 0 need to be computed — this is the computational
# saving that allows 1000× parameter expansion with constant FLOP count.

def moe_output(
    x: np.ndarray,
    gate_values: np.ndarray,        # G(x) — sparse n-dim vector
    expert_outputs: list[np.ndarray], # E_i(x) for each expert i
) -> np.ndarray:
    """Weighted sum of expert outputs, skipping zero-gated experts."""
    result = np.zeros_like(expert_outputs[0])
    for g, e in zip(gate_values, expert_outputs):
        if g != 0.0:                 # sparse: skip expert if gate = 0
            result = result + g * e
    return result


# ── Softmax gating (Section 2.1, Eq. 2) ───────────────────────────────────────
# Simple (non-sparse) baseline: G_σ(x) = Softmax(x · W_g)

def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - float(logits.max()))
    out: np.ndarray = e / float(e.sum())
    return out

def softmax_gating(x: np.ndarray, W_g: np.ndarray) -> np.ndarray:
    """G_σ(x) = Softmax(x · W_g)  — dense; all experts receive weight > 0."""
    logits: np.ndarray = x @ W_g
    return softmax(logits)


# ── Noisy top-k gating (Section 2.1, Eqs. 3–5) ────────────────────────────────
# Key insight: add tunable Gaussian noise before taking top-k.
# Noise aids load balancing (Appendix A) — experts that miss top-k one step are
# more likely to be selected the next, preventing winner-takes-all collapse.

def softplus(x: float) -> float:
    return math.log(1.0 + math.exp(x))  # smooth approximation to ReLU

def noisy_top_k_gating(
    x: np.ndarray,
    W_g: np.ndarray,
    W_noise: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    G(x) = Softmax(KeepTopK(H(x), k))                    (Eq. 3)
    H(x)_i = (x · W_g)_i + N(0,1) · Softplus((x · W_noise)_i)  (Eq. 4)
    KeepTopK(v, k)_i = v_i if top-k else -∞              (Eq. 5)
    """
    logits: np.ndarray = x @ W_g
    noise_scale = np.array([softplus(float(s)) for s in x @ W_noise])
    noise       = np.random.standard_normal(len(logits))
    H_x         = logits + noise * noise_scale             # Eq. 4 (H(x))
    # KeepTopK: set non-top-k elements to -inf
    H_sparse    = H_x.copy()
    if k < len(H_x):
        threshold_idx = np.argsort(H_x)[:-k]               # indices of non-top-k
        H_sparse[threshold_idx] = -np.inf                   # → gate = 0 after softmax
    return softmax(H_sparse)                               # Eq. 3


# ── Load-balancing losses (Section 4 & Appendix A) ────────────────────────────
# Without these, gating collapses: a few experts receive all tokens because they
# train faster, get selected more, and train even faster — a self-reinforcing loop.

def coefficient_of_variation(values: np.ndarray) -> float:
    """CV = std / mean — used to measure load balance across experts."""
    mean = float(values.mean())
    std  = float(values.std())
    if mean == 0.0:
        return 0.0
    return std / mean

def importance_loss(
    gate_values_batch: np.ndarray,   # shape (batch, n_experts)
    w_importance: float,
) -> float:
    """
    Importance(X)_i = Σ_{x ∈ X} G(x)_i               (Eq. 6)
    L_importance(X) = w_importance · CV(Importance(X))²  (Eq. 7)
    Encourages all experts to receive equal total gate weight.
    """
    importance    = gate_values_batch.sum(axis=0)      # shape (n_experts,)
    cv            = coefficient_of_variation(importance)
    return w_importance * cv ** 2

def load_probability(
    x: np.ndarray,
    W_g: np.ndarray,
    W_noise: np.ndarray,
    k: int,
    i: int,
) -> float:
    """
    P(x, i) = Φ((x·W_g)_i - kth_excluding(H(x),k,i)) / Softplus((x·W_noise)_i))
                                                              (Appendix A, Eq. 9)
    Smooth estimate of whether expert i would be in the top-k gate.
    Differentiable via noise term → allows gradient to reach W_noise.
    """
    from scipy import stats  # type: ignore[import-untyped]
    logits     = x @ W_g
    noise_std  = np.array([softplus(float(s)) for s in x @ W_noise])
    H_x        = logits.copy()  # without random noise, for a clean probability
    # Find the k-th largest excluding component i
    H_without_i = np.delete(H_x, i)
    if k <= len(H_without_i):
        kth_val = float(np.sort(H_without_i)[-k])
    else:
        kth_val = float(-np.inf)
    denom = float(noise_std[i]) if float(noise_std[i]) > 1e-9 else 1e-9
    z = (float(logits[i]) - kth_val) / denom
    return float(stats.norm.cdf(z))

def load_loss(
    inputs_batch: np.ndarray,        # shape (batch, d_model)
    W_g: np.ndarray,
    W_noise: np.ndarray,
    k: int,
    w_load: float,
) -> float:
    """
    Load(X)_i = Σ_{x ∈ X} P(x, i)                      (Appendix A, Eq. 10)
    L_load(X) = w_load · CV(Load(X))²                    (Eq. 11)
    Controls per-expert token count — important for distributed memory balance.
    """
    n_experts = W_g.shape[1]
    loads = np.zeros(n_experts)
    for x in inputs_batch:
        for i in range(n_experts):
            loads[i] += load_probability(x, W_g, W_noise, k, i)
    cv = coefficient_of_variation(loads)
    return w_load * cv ** 2


# ── Hierarchical MoE (Appendix B, Eq. 12) ─────────────────────────────────────
# Reduces O(n) branching factor for thousands of experts by using two-level gating:
# primary gating selects a group; secondary gating selects an expert within group.

def hierarchical_moe_output(
    x: np.ndarray,
    G_primary: np.ndarray,                          # shape (a,)
    G_secondary: list[np.ndarray],                  # list of a vectors, each shape (b,)
    experts: list[list[np.ndarray]],                # experts[i][j] = E_{i,j}(x) output
) -> np.ndarray:
    """
    y_H = Σ_i Σ_j G_primary(x)_i · G_i(x)_j · E_{i,j}(x)   (Eq. 12)
    """
    result = np.zeros_like(experts[0][0])
    for i, (g_p, g_s_vec) in enumerate(zip(G_primary, G_secondary)):
        if g_p == 0.0:
            continue
        for j, (g_s, e) in enumerate(zip(g_s_vec, experts[i])):
            if g_s != 0.0:
                result = result + g_p * g_s * e
    return result


# ── Expert specialisation (Section 5, Appendix E) ─────────────────────────────
# After training on translation, each expert learns a semantic niche.
# This function simulates measuring top-k token affinity for a given expert.

def expert_top_tokens(
    gate_logits: np.ndarray,   # shape (n_tokens, n_experts)
    expert_idx: int,
    top_n: int = 5,
) -> list[int]:
    """Return indices of tokens that most strongly route to expert_idx."""
    affinities = gate_logits[:, expert_idx]
    return list(np.argsort(affinities)[-top_n:][::-1])


# ── Shrinking batch problem (Section 3.1) ─────────────────────────────────────
# With n experts and batch b, each expert sees ≈ kb/n examples.
# Adding d-way data parallelism multiplies expert batch by d (Section 3.1).

def effective_expert_batch(
    batch_size: int,
    n_experts: int,
    k: int,
    n_data_parallel_devices: int,
) -> float:
    """
    Effective expert batch = k · b · d / n   (Section 3.1 analysis)
    Larger cluster → bigger expert batches → better GPU utilisation.
    """
    return (k * batch_size * n_data_parallel_devices) / n_experts


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_softmax_gating_sums_to_one() -> None:
    """All gate weights sum to 1 (dense softmax gating, Eq. 2)."""
    rng = np.random.default_rng(0)
    x   = rng.standard_normal(8)
    W_g = rng.standard_normal((8, 4))
    g   = softmax_gating(x, W_g)
    assert abs(float(g.sum()) - 1.0) < 1e-9

def test_top_k_gating_sparsity() -> None:
    """Noisy top-k gating has exactly k non-zero gates (Eq. 3-5)."""
    rng     = np.random.default_rng(1)
    x       = rng.standard_normal(8)
    W_g     = rng.standard_normal((8, 6))
    W_noise = rng.standard_normal((8, 6))
    g       = noisy_top_k_gating(x, W_g, W_noise, k=2)
    assert int((g > 0).sum()) == 2

def test_moe_output_skips_zero_gated_experts() -> None:
    """Experts with gate = 0 contribute nothing to the output (Eq. 1)."""
    gate_values    = np.array([0.5, 0.0, 0.5])
    expert_outputs = [np.array([1.0, 0.0]), np.array([99.0, 99.0]), np.array([0.0, 1.0])]
    y = moe_output(np.zeros(4), gate_values, expert_outputs)
    # Expert 1 (value 99) has gate=0 — must not appear in output
    assert abs(float(y[0]) - 0.5) < 1e-9
    assert abs(float(y[1]) - 0.5) < 1e-9

def test_importance_loss_zero_when_balanced() -> None:
    """CV = 0 when all experts receive equal gate weight → L_importance = 0."""
    n_experts = 4
    batch     = 8
    # Uniform gate values
    gates     = np.ones((batch, n_experts)) / n_experts
    assert abs(importance_loss(gates, w_importance=1.0)) < 1e-9

def test_effective_expert_batch_scales_with_devices() -> None:
    """More data-parallel devices → larger expert batch (Section 3.1)."""
    b1 = effective_expert_batch(256, 16, 2, 1)
    b4 = effective_expert_batch(256, 16, 2, 4)
    assert b4 == 4 * b1

def test_hierarchical_moe_output_shape() -> None:
    """Hierarchical MoE output has same shape as a single expert output."""
    d = 4
    G_primary   = np.array([0.6, 0.4])
    G_secondary = [np.array([0.7, 0.3]), np.array([0.5, 0.5])]
    experts     = [[np.ones(d), np.zeros(d)], [np.zeros(d), np.ones(d)]]
    y = hierarchical_moe_output(np.zeros(d), G_primary, G_secondary, experts)
    assert y.shape == (d,)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: load_loss via load_probability — requires scipy for Φ (normal CDF); excluded
#   to keep stdlib+numpy only; the concept is illustrated in the function body
# uncovered: distributed training (data + model parallelism mix, Section 3.1) — hardware topology
# uncovered: 1B-word / 100B-word language model experiments (Section 5.1-5.2) — large-scale training
# uncovered: machine translation results and expert specialisation table (Appendix E) — dataset-dependent
