"""
Fedus, Zoph & Shazeer (2021) — "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

# ── Mixture-of-Experts Background ────────────────────────────────────────────────

# paper §2.1: prior MoE (Shazeer et al. 2017) routes each token to top-k experts.
# Top-k=2 was considered necessary for learning non-trivial routing gradients.
# Switch Transformer simplifies to k=1 (a single expert per token).

@dataclass
class MoELayer:
    """Standard Mixture-of-Experts layer with top-k routing (§2.1, Eq. 1–2).

    Given N experts E_1…E_N and token representation x:
      1. Router computes logits h(x) = W_r · x  (router weight matrix W_r)
      2. Softmax over N experts → gate probabilities p_i(x)
      3. Output = sum_{i in top_k} p_i(x) * E_i(x)
    """
    num_experts: int
    top_k:       int   # number of experts each token is routed to; k=1 for Switch


def moe_gate_probabilities(
    token_repr: np.ndarray,    # shape (d_model,)
    router_weights: np.ndarray, # shape (num_experts, d_model)
) -> np.ndarray:
    """Compute per-expert gate values p_i(x) via softmax (§2.1, Eq. 1)."""
    logits: np.ndarray = router_weights @ token_repr           # shape (num_experts,)
    exp_logits: np.ndarray = np.exp(logits - logits.max())    # numerically stable softmax
    result: np.ndarray = exp_logits / exp_logits.sum()
    return result


# ── Switch Routing (k=1) ──────────────────────────────────────────────────────────

@dataclass
class SwitchLayer:
    """Switch Transformer's simplified routing: each token goes to exactly one expert (§2.1).

    Benefits of k=1 routing:
      (1) Router computation halved — only need to compute the argmax expert
      (2) Expert capacity buffer can be halved (each token occupies one slot)
      (3) Communication costs are reduced (no second all-to-all for k=2)
    """
    num_experts:     int
    capacity_factor: float = 1.0   # paper: typically 1.0–2.0; controls buffer size

    def route_token(self, gate_probs: np.ndarray) -> int:
        """Select the single best expert for this token (§2.1)."""
        return int(np.argmax(gate_probs))  # paper: argmax of softmax probabilities


# ── Expert Capacity ───────────────────────────────────────────────────────────────

def expert_capacity(
    tokens_per_batch: int,
    num_experts:      int,
    capacity_factor:  float = 1.0,
) -> int:
    """Compute the per-expert token buffer size (§2.2, Eq. 3).

    expert_capacity = (tokens_per_batch / num_experts) * capacity_factor

    Tokens beyond capacity are "dropped" — passed directly to the next layer via
    residual connection without expert processing.  capacity_factor > 1 adds buffer
    to accommodate uneven routing but wastes compute on padding.
    """
    base = tokens_per_batch / num_experts
    return int(base * capacity_factor)


# ── Auxiliary Load-Balancing Loss ─────────────────────────────────────────────────

def auxiliary_load_balance_loss(
    gate_probs: np.ndarray,     # shape (T, N): per-token softmax probabilities
    expert_assignments: np.ndarray,  # shape (T,): argmax expert index per token
    num_experts: int,
    alpha: float = 1e-2,        # paper: alpha=1e-2 throughout (§2.2)
) -> float:
    """Auxiliary loss to encourage uniform token distribution across experts (§2.2, Eq. 4–6).

    loss = alpha * N * sum_i(f_i * P_i)

    f_i = fraction of tokens dispatched to expert i  (from hard argmax — not differentiable)
    P_i = mean gate probability allocated to expert i (from softmax — differentiable)

    Minimized when all f_i = P_i = 1/N (perfectly uniform routing).
    Multiplied by N so the loss magnitude stays constant as N grows.
    """
    T = len(expert_assignments)
    N = num_experts

    # f_i: fraction of tokens that were hard-routed to expert i (§2.2, Eq. 5)
    f = np.zeros(N)
    for expert_idx in expert_assignments:
        f[expert_idx] += 1
    f = f / T

    # P_i: mean soft probability assigned to expert i (§2.2, Eq. 6)
    P = gate_probs.mean(axis=0)   # shape (N,)

    return float(alpha * N * np.dot(f, P))


# ── Switch Transformer Block ──────────────────────────────────────────────────────

@dataclass
class SwitchTransformerBlock:
    """One encoder block of the Switch Transformer (§2.3, Figure 1).

    Replaces every other dense FFN in a T5 encoder with a Switch FFN layer.
    The dense self-attention is unchanged; only the feed-forward sublayer is sparse.
    """
    d_model:         int
    num_experts:     int
    d_ff:            int            # per-expert FFN inner dimension
    capacity_factor: float = 1.0

    @property
    def total_params(self) -> int:
        """Total params in the Switch FFN (all experts combined).
        Each expert has 2 * d_model * d_ff params (two linear layers).
        Dense FFN would have 2 * d_model * d_ff — same FLOPs but 1/num_experts the expert compute.
        """
        return 2 * self.d_model * self.d_ff * self.num_experts

    @property
    def flops_per_token(self) -> int:
        """FLOPs for forward pass of ONE token through one Switch FFN (§1).
        Same as a single dense FFN regardless of num_experts — that's the key efficiency claim.
        """
        return 2 * 2 * self.d_model * self.d_ff   # two matmuls, each 2*d_in*d_out FLOPs


# ── Training Stability Techniques ────────────────────────────────────────────────

@dataclass
class SwitchTrainingConfig:
    """Training stability improvements introduced by Switch Transformers (§4).

    Three key innovations beyond standard T5 training:
      (1) Selective precision: router + loss in float32; expert compute in bfloat16
      (2) Router z-loss: penalize large logits before softmax to reduce instability
      (3) Expert dropout: higher dropout rate (0.4) inside expert layers during fine-tuning
    """
    router_dtype:         str   = "float32"    # router weights kept in float32 (§4.1)
    expert_dtype:         str   = "bfloat16"   # expert FFN weights use lower precision
    router_z_loss_coeff:  float = 1e-3         # z-loss to penalize large router logits (§4.3)
    expert_dropout_rate:  float = 0.4          # higher dropout inside experts for fine-tuning (§4.4)
    # note: selective precision (float32 router + bfloat16 experts) was key to enabling
    # stable bfloat16 training for the first time at this scale (§4.1)


# ── Expert Parallelism ────────────────────────────────────────────────────────────

@dataclass
class ExpertParallelism:
    """Data, model, and expert parallelism combined in Switch Transformers (§5).

    Each expert resides on a different device. A token is dispatched to the device
    that holds its selected expert via an all-to-all communication pass.
    """
    num_cores:       int   # total accelerator cores (TPU chips)
    num_experts:     int   # experts per Switch layer; one expert per core is typical
    model_parallel:  int   # number of cores used for model (tensor) parallelism
    data_parallel:   int   # number of data-parallel replicas

    @property
    def experts_per_core(self) -> float:
        return self.num_experts / self.num_cores


# ── Distillation of Sparse to Dense ──────────────────────────────────────────────

@dataclass
class SparseDistillationResult:
    """Results of distilling a sparse Switch model into a dense student (§6).

    Key finding: a small dense student trained via knowledge distillation from
    a large sparse teacher retains ~30% of the quality gains.
    The sparse teacher can be 100× larger (in parameters) than the dense student.
    """
    teacher_params:    int     # sparse model parameter count
    student_params:    int     # dense student parameter count
    quality_retention: float   # fraction of sparse model's quality gain preserved (~0.30)

    @property
    def compression_ratio(self) -> float:
        return self.teacher_params / self.student_params


# ── Examples ─────────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_switch_routing_k1() -> None:
    # k=1 routing: token goes to the single highest-probability expert (§2.1)
    layer = SwitchLayer(num_experts=4)
    rng = np.random.default_rng(0)
    gate_probs = np.array([0.1, 0.6, 0.2, 0.1])  # expert 1 gets highest prob
    chosen = layer.route_token(gate_probs)
    assert chosen == 1


def test_example_expert_capacity_buffer() -> None:
    # capacity_factor > 1 adds buffer to handle uneven routing (§2.2)
    tokens, experts = 1024, 8
    tight  = expert_capacity(tokens, experts, capacity_factor=1.0)
    buffered = expert_capacity(tokens, experts, capacity_factor=1.5)
    assert tight == 128
    assert buffered == 192
    assert buffered > tight


def test_example_auxiliary_loss_encourages_uniform_routing() -> None:
    # uniform routing minimizes the auxiliary load-balancing loss (§2.2)
    N, T = 4, 100
    rng = np.random.default_rng(42)

    # perfectly uniform: each token assigned to expert in round-robin
    uniform_assignments = np.tile(np.arange(N), T // N + 1)[:T]
    uniform_gate_probs  = np.full((T, N), 1.0 / N)
    loss_uniform = auxiliary_load_balance_loss(uniform_gate_probs, uniform_assignments, N)

    # concentrated: all tokens go to expert 0
    skewed_assignments = np.zeros(T, dtype=int)
    skewed_gate_probs  = np.column_stack([
        np.ones(T) * 0.97,
        np.ones(T) * 0.01,
        np.ones(T) * 0.01,
        np.ones(T) * 0.01,
    ])
    loss_skewed = auxiliary_load_balance_loss(skewed_gate_probs, skewed_assignments, N)

    assert loss_uniform < loss_skewed


def test_example_sparse_flops_constant_with_experts() -> None:
    # FLOPs per token are constant regardless of num_experts — the key efficiency claim (§1)
    block_4  = SwitchTransformerBlock(d_model=512, num_experts=4,   d_ff=2048)
    block_64 = SwitchTransformerBlock(d_model=512, num_experts=64,  d_ff=2048)
    assert block_4.flops_per_token == block_64.flops_per_token


def test_example_sparse_distillation_compression() -> None:
    # a 99%-smaller dense model retains ~30% of the sparse model's quality gain (§6)
    result = SparseDistillationResult(
        teacher_params=1_000_000_000,
        student_params=10_000_000,
        quality_retention=0.30,
    )
    assert result.compression_ratio == 100.0
    assert 0.25 < result.quality_retention < 0.35


def test_example_moe_gate_probs_sum_to_one() -> None:
    # softmax gate probabilities are a valid probability distribution (§2.1)
    rng = np.random.default_rng(7)
    d_model, N = 64, 8
    token  = rng.standard_normal(d_model)
    router = rng.standard_normal((N, d_model))
    probs  = moe_gate_probabilities(token, router)
    assert abs(probs.sum() - 1.0) < 1e-6
    assert (probs >= 0).all()


# ── Uncovered ─────────────────────────────────────────────────────────────────────
# uncovered: Mesh-TensorFlow sharding implementation — systems engineering; no code insight
# uncovered: multilingual results across 101 languages — empirical tables; not algorithmic
# uncovered: router z-loss formulation details — numerical stability trick; minor variant of the aux loss
# uncovered: fine-tuning regime differences — empirical observations; well-described in §4.4
# uncovered: trillion-parameter model parallelism layout — hardware-specific configuration detail
