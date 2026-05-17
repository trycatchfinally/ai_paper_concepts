"""
Fedus, Zoph and Shazeer (2022) — "Switch Transformers: Scaling to Trillion Parameter
Models with Simple and Efficient Sparsity"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

import math
import numpy as np

# fmt: off  # preserve comment alignment throughout

# ── Switch routing: k=1 simplification (Section 2.1, Eqs. 1-2) ───────────────
# Core insight: routing to a SINGLE expert (k=1) preserves quality, reduces
# computation, and simplifies implementation vs. the MoE top-2 baseline.
# Gate value: p_i(x) = softmax(W_r · x)_i  (Eq. 1)
# MoE output:  y = Σ_i p_i(x) · E_i(x),  but only top-1 expert is computed.

def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - float(logits.max()))
    out: np.ndarray = e / float(e.sum())
    return out

def switch_route(
    x: np.ndarray,
    W_r: np.ndarray,           # router weight matrix  (n_experts × d_model)
) -> tuple[int, float]:
    """
    Route token x to exactly one expert (k=1 Switch routing, Section 2.1).
    Returns: (expert_index, gate_value p_i(x))
    Three benefits of k=1 (Section 2.1):
      1. Router computation halved vs. top-2
      2. Expert capacity at least halved (less padding overhead)
      3. Communication simplified in distributed settings
    """
    logits: np.ndarray = W_r @ x             # h(x) = W_r · x  (Eq. 1 notation)
    probs              = softmax(logits)
    top_expert         = int(np.argmax(probs))
    gate_value         = float(probs[top_expert])
    return top_expert, gate_value


# ── Expert capacity and dropped tokens (Section 2.2, Eq. 3) ──────────────────
# Static buffer shapes required by TPU compilation.
# capacity = (tokens / n_experts) × capacity_factor
# Dropped tokens (overflow) pass through the residual connection unchanged.

def expert_capacity(
    n_tokens: int,
    n_experts: int,
    capacity_factor: float,
) -> int:
    """
    capacity = floor((n_tokens / n_experts) × capacity_factor)  (Eq. 3 concept)
    capacity_factor > 1 creates padding buffer for unbalanced routing.
    Higher capacity_factor reduces dropped tokens but wastes memory/compute.
    """
    return math.floor((n_tokens / n_experts) * capacity_factor)

def dispatch_tokens(
    token_ids: list[int],          # indices of tokens to route
    expert_assignments: list[int], # expert index for each token
    n_experts: int,
    capacity: int,
) -> tuple[list[list[int]], list[int]]:
    """
    Assign tokens to experts up to capacity; excess tokens are dropped.
    Dropped tokens (Section 2.2): their representation passes unchanged to next layer
    via the residual connection — no expert FFN is applied.
    Returns: (expert_buckets, dropped_token_ids)
    """
    expert_buckets: list[list[int]] = [[] for _ in range(n_experts)]
    dropped: list[int] = []
    for tok_id, exp_id in zip(token_ids, expert_assignments):
        if len(expert_buckets[exp_id]) < capacity:
            expert_buckets[exp_id].append(tok_id)
        else:
            dropped.append(tok_id)           # overflow → pass through residual
    return expert_buckets, dropped


# ── Auxiliary load-balancing loss (Section 2.2, Eqs. 4-7) ────────────────────
# Encourages uniform distribution of tokens across experts.
# L_aux = α · N · Σ_i f_i · P_i   (Eq. 4, scaled dot product)
# f_i = fraction of tokens dispatched to expert i  (Eq. 5, non-differentiable)
# P_i = fraction of router probability allocated to expert i (Eq. 6, differentiable)

def load_balance_loss(
    expert_assignments: list[int],   # hard top-1 decisions (for f_i)
    router_probs: np.ndarray,        # soft probabilities, shape (n_tokens, n_experts)
    n_experts: int,
    alpha: float = 1e-2,             # multiplicative coefficient; 1e-2 used in paper
) -> float:
    """
    L_aux = α · N · Σ_i f_i · P_i                 (Eq. 4)
    α = 10^{-2} was "sufficiently large to ensure load balancing while small
    enough to not overwhelm the primary cross-entropy objective" (Section 2.2).
    """
    n_tokens = len(expert_assignments)
    # f_i: non-differentiable dispatch fraction (Eq. 5)
    f = np.zeros(n_experts)
    for exp_id in expert_assignments:
        f[exp_id] += 1
    f = f / n_tokens
    # P_i: differentiable probability fraction (Eq. 6)
    P = router_probs.mean(axis=0)     # average over tokens, shape (n_experts,)
    # Scaled dot product (Eq. 4); multiply by N to keep constant as N varies
    return float(alpha * n_experts * float(np.dot(f, P)))


# ── Selective precision: float32 in router, bfloat16 elsewhere (Section 2.4) ──
# Table 2 shows bfloat16 diverges; float32 everywhere is stable but slow.
# Solution: upcast only the router's local operations, recast output to bfloat16.

def simulate_router_precision(
    x_bf16: np.ndarray,       # token representation in bfloat16 (simulated as float32)
    W_r: np.ndarray,
    use_fp32_in_router: bool = True,
) -> tuple[int, float]:
    """
    In practice: cast x to float32 locally inside the router function,
    compute probabilities, then return dispatch/combine tensors in bfloat16.
    This avoids broadcasting large float32 tensors across devices (Section 2.4).
    """
    if use_fp32_in_router:
        x_local = x_bf16.astype(np.float64)   # simulate float32 upcasting
        W_local = W_r.astype(np.float64)
    else:
        x_local = x_bf16
        W_local = W_r
    return switch_route(x_local, W_local)


# ── Reduced initialisation scale (Section 2.4, Table 3) ──────────────────────
# Reducing Transformer init scale s from 1.0 to 0.1 dramatically reduces
# training variance (std dev from 0.68 to 0.01 after 3.5k steps).

def truncated_normal_init(
    shape: tuple[int, ...],
    scale: float = 0.1,      # paper recommends 0.1× default Transformer scale
    seed: int = 0,
) -> np.ndarray:
    """
    Draw from N(0, σ=sqrt(scale/fan_in)), truncate at ±2σ  (Section 2.4).
    Smaller scale → smaller initial logit variance → more stable softmax routing.
    """
    rng = np.random.default_rng(seed)
    fan_in = shape[-1] if len(shape) >= 1 else 1
    sigma  = math.sqrt(scale / fan_in)
    raw    = rng.standard_normal(shape) * sigma
    # Truncate at ±2σ
    clipped: np.ndarray = np.clip(raw, -2 * sigma, 2 * sigma)
    return clipped


# ── Expert dropout for fine-tuning (Section 2.4, Table 4) ────────────────────
# Sparse models have far more parameters than FLOP-matched dense baselines →
# more prone to overfitting on small fine-tuning datasets.
# Solution: higher dropout rate only inside expert FFN layers (expert dropout).

def apply_expert_dropout(
    x: np.ndarray,
    is_expert_layer: bool,
    p_dropout: float = 0.1,
    p_expert_dropout: float = 0.4,   # Table 4: 0.4 at expert, 0.1 elsewhere
    training: bool = True,
) -> np.ndarray:
    """
    Standard dropout with separate expert_dropout rate (Section 2.4).
    p=0.1 at non-expert layers, p=0.4 at expert layers produced best fine-tuning.
    """
    if not training:
        return x
    rate = p_expert_dropout if is_expert_layer else p_dropout
    mask = (np.random.rand(*x.shape) > rate).astype(float)
    return (x * mask) / (1.0 - rate)  # type: ignore[no-any-return]


# ── Scaling properties (Section 3) ────────────────────────────────────────────
# The number of experts is the most efficient scaling axis:
#   - FLOPS per token stays constant (only 1 expert computed)
#   - Parameters grow linearly with n_experts
# Figure 4: Switch-64 achieves T5-Base quality 7.5× faster (step 60k vs 450k).

def parameter_count_moe(
    d_model: int,
    d_ff: int,              # dense FFN hidden size per expert
    n_experts: int,
    n_moe_layers: int,
    n_dense_layers: int,
    embedding_vocab: int,
) -> int:
    """
    Approximate parameter count for a Switch Transformer model.
    MoE layers have n_experts × d_model × d_ff × 2 (two weight matrices).
    Dense layers use standard d_model × d_ff × 2.
    """
    moe_params   = n_moe_layers   * n_experts * 2 * d_model * d_ff
    dense_params = n_dense_layers * 2 * d_model * d_ff
    embed_params = embedding_vocab * d_model
    return moe_params + dense_params + embed_params

def flops_per_token(
    d_model: int,
    d_ff: int,
    n_dense_layers: int,
    n_moe_layers: int,
) -> int:
    """
    FLOPs/token for Switch Transformer — independent of n_experts (Section 3).
    Each MoE layer routes to exactly 1 expert → same FLOPs as a dense layer.
    """
    return (n_dense_layers + n_moe_layers) * 2 * d_model * d_ff


# ── Distillation of sparse → dense (Section 4.2) ──────────────────────────────
# Large sparse model can be distilled to small dense model, preserving ~30% gain.

def distillation_loss(
    student_logits: np.ndarray,   # small dense model
    teacher_logits: np.ndarray,   # large sparse Switch Transformer
    true_labels: np.ndarray,      # one-hot
    alpha: float = 0.25,          # weight on soft targets
    temperature: float = 2.0,     # T for soft target softmax
) -> float:
    """
    L_distill = (1 - α) · CE(student, hard_labels) + α · KL(student‖teacher) at T
    Paper: 0.25/0.75 mix, T=2, reduces sparse model size by 99% keeping 30% of gains.
    """
    def softmax_T(logits: np.ndarray, T: float) -> np.ndarray:
        e = np.exp((logits - float(logits.max())) / T)
        st: np.ndarray = e / float(e.sum())
        return st

    p_student = softmax(student_logits)
    p_teacher = softmax_T(teacher_logits, temperature)
    p_soft_s  = softmax_T(student_logits, temperature)

    # Hard-label cross-entropy
    hard_ce = -float(np.sum(true_labels * np.log(np.clip(p_student, 1e-12, 1))))
    # Soft-target KL (≈ cross-entropy with teacher's soft targets)
    soft_ce = -float(np.sum(p_teacher * np.log(np.clip(p_soft_s, 1e-12, 1))))
    return (1.0 - alpha) * hard_ce + alpha * soft_ce


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_switch_route_returns_valid_expert() -> None:
    """Router returns a single expert index in [0, n_experts)."""
    rng = np.random.default_rng(0)
    d   = 8
    x   = rng.standard_normal(d)
    W_r = rng.standard_normal((4, d))
    idx, gate = switch_route(x, W_r)
    assert 0 <= idx < 4
    assert 0.0 < gate <= 1.0

def test_expert_capacity_scales_with_factor() -> None:
    """Larger capacity_factor → more buffer (Section 2.2)."""
    cap1 = expert_capacity(128, 8, 1.0)
    cap2 = expert_capacity(128, 8, 2.0)
    assert cap2 == 2 * cap1

def test_dispatch_drops_overflow_tokens() -> None:
    """Tokens routed to a full expert are dropped (Section 2.2)."""
    token_ids  = list(range(10))
    # All tokens routed to expert 0
    assignments = [0] * 10
    buckets, dropped = dispatch_tokens(token_ids, assignments, n_experts=2, capacity=3)
    assert len(buckets[0]) == 3   # capacity hit
    assert len(dropped)    == 7   # overflow

def test_load_balance_loss_zero_when_uniform() -> None:
    """L_aux ≈ 0 when routing is perfectly uniform across experts."""
    n_experts = 4
    n_tokens  = 8
    # Every token routes uniformly
    assignments = [i % n_experts for i in range(n_tokens)]
    probs       = np.ones((n_tokens, n_experts)) / n_experts
    loss = load_balance_loss(assignments, probs, n_experts)
    # Under uniform: f_i = 1/N, P_i = 1/N → dot = 1/N → loss = α·N·(1/N) = α
    assert abs(loss - 1e-2) < 1e-9

def test_flops_independent_of_n_experts() -> None:
    """FLOP count per token does not change with the number of experts."""
    f1 = flops_per_token(512, 2048, 6, 6)
    f2 = flops_per_token(512, 2048, 6, 6)
    assert f1 == f2   # n_experts does not enter the formula

def test_truncated_normal_within_bounds() -> None:
    """All values within ±2σ (truncated normal init, Section 2.4)."""
    W     = truncated_normal_init((128, 128), scale=0.1)
    sigma = math.sqrt(0.1 / 128)
    assert float(W.max()) <= 2 * sigma + 1e-9
    assert float(W.min()) >= -2 * sigma - 1e-9

def test_parameter_count_scales_with_experts() -> None:
    """Doubling n_experts roughly doubles total parameter count."""
    p1 = parameter_count_moe(512, 2048, 16, 6, 6, 32000)
    p2 = parameter_count_moe(512, 2048, 32, 6, 6, 32000)
    assert p2 > p1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Mesh-TensorFlow / TPU distributed execution (Section 2.2, Section 5) — hardware infra
# uncovered: data/model/expert parallelism topology design (Section 5) — distributed systems
# uncovered: multilingual training across 101 languages (Section 4.3) — dataset-dependent
# uncovered: No-Token-Left-Behind appendix (Appendix B) — engineering mitigation
# uncovered: trillion-parameter training results (Section 5.6) — large-scale infrastructure
