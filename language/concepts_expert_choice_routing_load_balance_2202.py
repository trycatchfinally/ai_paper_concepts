"""
Zhou et al. (2022) — "Mixture-of-Experts with Expert Choice Routing"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

import math
import numpy as np

# fmt: off  # preserve comment alignment throughout

# ── Motivation: pitfalls of token-choice routing (Section 3.1) ────────────────
# Three failures of conventional MoE (each token selects top-k experts):
#  1. Load imbalance — some experts get 20-40% over-capacity, tokens dropped
#  2. Under-specialisation — auxiliary loss trades balance vs. specialisation
#  3. Uniform compute — every token gets exactly k experts regardless of difficulty

# ── Expert choice routing: experts select tokens (Section 3.2) ────────────────
# Instead of tokens choosing experts, each expert independently selects its
# top-k tokens from the batch — this guarantees perfect load balance by design.

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - float(x.max()))
    out: np.ndarray = e / float(e.sum())
    return out

def expert_choice_bucket_size(
    n_tokens: int,
    n_experts: int,
    capacity_factor: float,
) -> int:
    """
    k = floor(n_tokens × capacity_factor / n_experts)   (Eq. 1 in paper)
    capacity_factor c = average number of experts each token receives.
    c=2 matches the computation of GShard top-2 gating (Section 3.4).
    """
    return math.floor(n_tokens * capacity_factor / n_experts)

def token_to_expert_affinity(
    X: np.ndarray,      # token representations, shape (n_tokens, d_model)
    W_g: np.ndarray,    # expert embeddings, shape (d_model, n_experts)
) -> np.ndarray:
    """
    S = softmax(X W_g),  shape (n_tokens, n_experts)   (Eq. 2)
    Entry S[j, i] represents token j's affinity for expert i.
    """
    logits: np.ndarray = X @ W_g                 # (n_tokens, n_experts)
    # Softmax over expert dimension for each token
    S: np.ndarray = np.array([softmax(row) for row in logits])
    return S

def expert_choice_routing(
    X: np.ndarray,      # shape (n_tokens, d_model)
    W_g: np.ndarray,    # shape (d_model, n_experts)
    k: int,             # bucket size per expert
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Expert choice routing (Section 3.2, Equations 2-4).
    Returns (I, G, P):
      I[i, j] — index of j-th selected token for expert i
      G[i, j] — gate weight for expert i's j-th token
      P[i, j, :] — one-hot selector for gathering tokens (einsum handle)

    Each expert selects TopK tokens along the token dimension of S^T.
    Perfect load balance: every expert gets exactly k tokens.
    Variable experts per token: token may be selected by 0 or many experts.
    """
    S  = token_to_expert_affinity(X, W_g)         # (n_tokens, n_experts)
    S_T = S.T                                     # (n_experts, n_tokens)
    n_experts, n_tokens = S_T.shape

    I_list: list[np.ndarray] = []
    G_list: list[np.ndarray] = []
    P_list: list[np.ndarray] = []

    for i in range(n_experts):
        # TopK tokens for expert i along token dimension
        topk_indices = np.argsort(S_T[i])[-k:][::-1]  # descending
        I_list.append(topk_indices)
        gate_vals = S_T[i][topk_indices]
        G_list.append(gate_vals)
        # One-hot rows: P[i, j, t] = 1 if expert i's j-th selection is token t
        P_rows = np.zeros((k, n_tokens))
        for j, tok_idx in enumerate(topk_indices):
            P_rows[j, tok_idx] = 1.0
        P_list.append(P_rows)

    I = np.array(I_list)                           # (n_experts, k)
    G = np.array(G_list)                           # (n_experts, k)
    P = np.array(P_list)                           # (n_experts, k, n_tokens)
    return I, G, P


# ── Expert FFN forward and output reconstruction (Section 3.2, Eqs. 3-4) ──────

def expert_ffn(
    x_in: np.ndarray,   # shape (k, d_model) — gathered tokens for one expert
    W1: np.ndarray,     # shape (d_model, d_ff)
    W2: np.ndarray,     # shape (d_ff, d_model)
) -> np.ndarray:
    """
    X_e[i] = ReLU(X_in[i] W1[i]) W2[i]   (Eq. 3, single expert)
    """
    hidden: np.ndarray = np.maximum(0, x_in @ W1)   # ReLU
    return hidden @ W2  # type: ignore[no-any-return]

def reconstruct_output(
    X_e: np.ndarray,    # (n_experts, k, d_model) — expert outputs
    G: np.ndarray,      # (n_experts, k) — gate weights
    P: np.ndarray,      # (n_experts, k, n_tokens) — one-hot selectors
    n_tokens: int,
    d_model: int,
) -> np.ndarray:
    """
    X_out = Σ_i einsum('ij,ijk,ijk->k', G_i, P_i, X_e_i)   (Eq. 4 concept)
    Accumulate each expert's weighted output back to token positions.
    """
    X_out = np.zeros((n_tokens, d_model))
    for i in range(len(X_e)):
        for j in range(X_e.shape[1]):
            gate  = float(G[i, j])
            token_one_hot = P[i, j]       # (n_tokens,) — selects exactly one token
            tok_idx = int(np.argmax(token_one_hot))
            X_out[tok_idx] += gate * X_e[i, j]
    return X_out


# ── Heterogeneity: variable experts per token (Section 4.5) ──────────────────
# In expert choice, different tokens receive different numbers of experts.
# Figure 3: ~74% of tokens get 1-2 experts, 23% get 3-4, only ~3% get 5+.
# This implicit heterogeneity is key — important/complex tokens get more compute.

def count_tokens_per_expert(
    I: np.ndarray,      # (n_experts, k) — token index assignments
    n_tokens: int,
) -> np.ndarray:
    """Count how many experts selected each token (variable per token)."""
    counts = np.zeros(n_tokens, dtype=int)
    for row in I:
        for tok_idx in row:
            counts[tok_idx] += 1
    return counts


# ── Capped expert choice with linear programming (Section 3.3) ───────────────
# To study the effect of heterogeneity, the paper adds a constraint: each token
# can be selected by at most b experts.  Solved with entropy-regularised LP.
# Here we demonstrate a simpler greedy approximation.

def capped_expert_choice(
    S: np.ndarray,      # (n_tokens, n_experts) affinity matrix
    k: int,             # bucket size per expert
    max_experts_per_token: int,   # b — cap on selections per token
) -> np.ndarray:
    """
    Greedy approximation to the entropy-regularised LP in Section 3.3.
    Full paper uses Dykstra's algorithm (100 iterations) for the exact solution.
    Returns binary assignment matrix A of shape (n_experts, n_tokens).
    """
    n_tokens, n_experts = S.shape
    A = np.zeros((n_experts, n_tokens), dtype=int)
    token_counts = np.zeros(n_tokens, dtype=int)  # how many times each token selected

    # Iterate by decreasing affinity — greedy assignment
    flat_indices  = np.argsort(S.T.ravel())[::-1]  # sorted (expert, token) pairs
    for flat_idx in flat_indices:
        i = int(flat_idx // n_tokens)   # expert
        j = int(flat_idx  % n_tokens)   # token
        if (A[i].sum() < k                   # expert not yet full
                and token_counts[j] < max_experts_per_token):
            A[i, j] = 1
            token_counts[j] += 1
    return A


# ── Load balance guarantee (Section 3.2 insight) ─────────────────────────────
# Proof that expert choice is perfectly balanced: each expert selects exactly k
# tokens, so load = k for all experts by construction — no auxiliary loss needed.

def verify_perfect_load_balance(I: np.ndarray, k: int) -> bool:
    """Every expert should have exactly k token assignments."""
    return bool(all(len(row) == k or int((row >= 0).sum()) == k for row in I))


# ── Training efficiency comparison (Section 4.2, Figure 2a) ──────────────────
# Expert choice reaches the same perplexity as GShard top-2 in <half the steps,
# and each step is 20% faster due to no load imbalance overhead.

def effective_training_speedup(
    steps_baseline: int,
    steps_ec: int,
    step_time_baseline_s: float,
    step_time_ec_s: float,
) -> float:
    """
    Wall-clock speedup = (steps_baseline × t_base) / (steps_ec × t_ec)
    Paper reports >2× speedup over GShard top-2 (Section 4.2).
    """
    wall_baseline = steps_baseline * step_time_baseline_s
    wall_ec       = steps_ec       * step_time_ec_s
    return wall_baseline / wall_ec


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_bucket_size_capacity_factor() -> None:
    """k doubles when capacity_factor doubles (Eq. 1)."""
    k1 = expert_choice_bucket_size(128, 8, 1.0)
    k2 = expert_choice_bucket_size(128, 8, 2.0)
    assert k2 == 2 * k1

def test_affinity_matrix_sums_to_one_per_token() -> None:
    """Each row of S sums to 1 (softmax over experts per token)."""
    rng = np.random.default_rng(0)
    X   = rng.standard_normal((6, 4))
    W_g = rng.standard_normal((4, 3))
    S   = token_to_expert_affinity(X, W_g)
    row_sums = S.sum(axis=1)
    assert all(abs(float(s) - 1.0) < 1e-9 for s in row_sums)

def test_expert_choice_perfect_load_balance() -> None:
    """Each expert selects exactly k tokens (perfect balance guarantee)."""
    rng = np.random.default_rng(1)
    n_tokens, n_experts, d = 12, 3, 4
    X   = rng.standard_normal((n_tokens, d))
    W_g = rng.standard_normal((d, n_experts))
    k   = 4
    I, G, P = expert_choice_routing(X, W_g, k)
    assert I.shape == (n_experts, k)
    assert G.shape == (n_experts, k)
    for row in I:
        assert len(row) == k

def test_reconstruct_output_shape() -> None:
    """Reconstructed output has same (n_tokens, d_model) shape as input."""
    rng = np.random.default_rng(2)
    n_tokens, n_experts, d, k_size = 8, 2, 4, 2
    X   = rng.standard_normal((n_tokens, d))
    W_g = rng.standard_normal((d, n_experts))
    I, G, P = expert_choice_routing(X, W_g, k_size)
    W1  = rng.standard_normal((d, d * 2))
    W2  = rng.standard_normal((d * 2, d))
    X_e_list = []
    for i in range(n_experts):
        x_in = X[I[i]]                           # gather tokens for expert i
        X_e_list.append(expert_ffn(x_in, W1, W2))
    X_e = np.array(X_e_list)
    X_out = reconstruct_output(X_e, G, P, n_tokens, d)
    assert X_out.shape == (n_tokens, d)

def test_count_tokens_per_expert_variable() -> None:
    """Some tokens may be selected by more experts than others."""
    I = np.array([[0, 1, 2], [1, 2, 3]])   # token 1 and 2 selected by both experts
    counts = count_tokens_per_expert(I, n_tokens=4)
    assert int(counts[1]) == 2
    assert int(counts[0]) == 1

def test_capped_expert_choice_respects_cap() -> None:
    """No token is selected by more than max_experts_per_token experts."""
    rng = np.random.default_rng(3)
    n_tokens, n_experts = 10, 4
    S   = rng.uniform(0, 1, (n_tokens, n_experts))
    A   = capped_expert_choice(S, k=3, max_experts_per_token=2)
    per_token = A.sum(axis=0)              # how many experts selected each token
    assert bool((per_token <= 2).all())

def test_effective_speedup_greater_than_one() -> None:
    """Expert choice faster than baseline → speedup > 1."""
    speedup = effective_training_speedup(
        steps_baseline=100_000,
        steps_ec=45_000,
        step_time_baseline_s=1.2,
        step_time_ec_s=1.0,
    )
    assert speedup > 1.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Dykstra's algorithm for entropy-regularised LP (Section 3.3) — optimisation solver
# uncovered: GSPMD 2D sharding for 8B/64E model (Section 3.4) — TPU infrastructure
# uncovered: GLUE/SuperGLUE fine-tuning evaluation (Section 4.4) — dataset-dependent
# uncovered: auto-regressive generation limitation (Section 6) — requires causal masking
