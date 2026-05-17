"""
Yang, Xu, Wu, Wang (2020) — "Multi-Task Reinforcement Learning with Soft Modularization"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any
import numpy as np


# ── Core idea: soft modularization ────────────────────────────────────────────
# §1: shared network backbone + per-task heads hurts performance because gradients
# from different tasks interfere. Explicitly partitioning into modules and routing
# between them reduces that interference — but hard routing (selecting one module
# per layer) introduces exponentially high variance in RL policy gradients.
# Solution: *soft* routing — a weighted combination of all modules.
# Advantages: differentiable end-to-end; no extra variance from discrete routing;
# modules share selectively across tasks without manual specification.

@dataclass
class MTRLSetup:
    """
    §3: multi-task RL setup — M tasks sampled from distribution p(T).
    Each task has its own MDP (S, A, P, R, H, γ).
    A single task-conditioned policy π(a | s, z_T) is learned across all tasks.
    """
    n_tasks:     int         # M — number of tasks
    state_dim:   int
    action_dim:  int
    gamma:       float = 0.99
    horizon:     int   = 200     # H — episode horizon


# ── Routing network architecture ─────────────────────────────────────────────
# §4.1: routing network inputs: state representation f(s_t) and task embedding h(z_T).
# Routing network has L-1 layers for L module layers in the base policy network.
# Each layer l outputs a probability vector p^l ∈ ℝ^{n×n}:
#   p^{l+1} = W_d^l(ReLU(W_u^l * p^l · (f(s_t) · h(z_T))))
# The first routing layer:
#   p^{l=1} = W_d^{l=1}(ReLU(f(s_t) · h(z_T)))
# Element-wise multiplication combines state and task information with routing probs.

def routing_probabilities(
    state_repr:   np.ndarray,   # f(s_t) ∈ ℝ^D — state representation
    task_embed:   np.ndarray,   # h(z_T) ∈ ℝ^D — task embedding
    n_modules:    int = 4,      # n — number of modules per layer
) -> np.ndarray:
    """
    §4.1 Eq. (5)-(7): routing probability vector p̂^l ∈ ℝ^{n×n} for one layer.
    p̂^l_{i,j} = exp(p^l_{i,j}) / Σ_j exp(p^l_{i,j})
    — probability of routing from module j in layer l to module i in layer l+1.
    """
    # Stub: combine state and task info (element-wise product), project to n×n routing weights
    combined = state_repr * task_embed                      # D-dim fused representation
    raw = np.random.randn(n_modules, n_modules)             # placeholder for learned W_d layer
    # softmax over j (columns): normalize each row so routing probs sum to 1
    raw -= raw.max(axis=1, keepdims=True)                   # numerical stability
    exp_p = np.exp(raw)
    result: np.ndarray[Any, np.dtype[Any]] = exp_p / exp_p.sum(axis=1, keepdims=True)
    return result         # p̂^l_{i,j} — row-wise softmax


# ── Base policy network forward pass ─────────────────────────────────────────
# §4.1 Eq. (8): input to module i in layer l+1 is a routing-weighted sum of
# all module outputs in layer l:
#   g_i^{l+1} = Σ_j p̂^l_{i,j} * ReLU(W_j^l * g_j^l)
# Each module W_j^l ∈ ℝ^{d×d} is a learned linear map.
# At the last layer, mean and variance of action distribution are computed (Eq. 9):
#   μ, σ = Σ_j W_j^L * g_j^L

def soft_module_forward(
    module_inputs:    list[np.ndarray],   # [g_0^l, …, g_{n-1}^l] — per-module inputs in layer l
    module_weights:   list[np.ndarray],   # [W_0^l, …, W_{n-1}^l] — per-module parameters
    routing_probs:    np.ndarray,         # p̂^l ∈ ℝ^{n × n} — routing probabilities
) -> list[np.ndarray]:
    """
    §4.1 Eq. (8): compute inputs for layer l+1 via weighted sum of module outputs.
    g_i^{l+1} = Σ_j p̂^l_{i,j} * ReLU(W_j^l @ g_j^l)
    """
    n = len(module_inputs)
    # compute ReLU(W_j^l @ g_j^l) for each source module j
    module_outputs = [
        np.maximum(0.0, module_weights[j] @ module_inputs[j])
        for j in range(n)
    ]
    # weighted sum for each destination module i
    next_inputs: list[np.ndarray] = []
    for i in range(n):
        weighted = sum(
            routing_probs[i, j] * module_outputs[j]
            for j in range(n)
        )
        next_inputs.append(weighted)
    return next_inputs


# ── Task-aware temperature weighting for multi-task optimization ───────────────
# §4.2: different tasks converge at different speeds. Use SAC's learned temperature
# α_i (entropy coefficient) as a proxy for task difficulty.
# High α_i → low entropy → policy is overconfident → the task needs more exploration.
# Task weight: w_i ∝ exp(−α_i); tasks with high α_i (overconfident) get downweighted.
# Objective reweighted: J_π(φ) = E_{T ~ p(T)} [w_T * J_{π,T}(φ)]

def task_weights_from_temperatures(
    alphas: np.ndarray,   # [α_1, …, α_M] — per-task SAC temperatures
) -> np.ndarray:
    """
    §4.2 Eq. (10): task weights inversely proportional to SAC temperature.
    w_i = exp(-α_i) / Σ_j exp(-α_j)
    Tasks with lower entropy (higher α) receive smaller optimization weight.
    """
    neg_exp = np.exp(-alphas)
    result: np.ndarray[Any, np.dtype[Any]] = neg_exp / neg_exp.sum()
    return result


# ── Hard routing vs. soft routing ─────────────────────────────────────────────
# §2 / §1: hard routing (Rosenbaum et al.) selects exactly one module per layer —
# equivalent to learning a discrete routing policy with RL.
# Problem in MT-RL: joint training of the routing policy + control policy introduces
# exponentially higher variance in policy gradients (temporal credit assignment
# through discrete routing choices at every step).
# Soft routing avoids this: weighted combination is differentiable →
# gradients flow through routing weights without added variance from discrete selection.

@dataclass
class RoutingComparison:
    """§2 / §1: hard vs. soft routing in RL."""
    hard_routing_differentiable: bool = False   # RL-based selection; non-differentiable
    soft_routing_differentiable: bool = True    # weighted sum via softmax; fully differentiable
    hard_routing_variance:       str  = "exponentially higher (discrete choices each step)"
    soft_routing_variance:       str  = "no added variance beyond standard policy gradient"
    hard_routing_mt10_success:   float = 0.208   # §5 Table 1: hard routing hurts on MT10
    soft_routing_mt10_success:   float = 0.870   # §5 Table 1: Ours (Shallow) on MT10-Fixed


# ── Meta-World benchmark results ──────────────────────────────────────────────
# §5.4 Table 1: soft modularization achieves ~24% absolute improvement over baselines on MT50.
# MT50-Fixed: Ours (Deep) = 60.0% vs MT-MH-SAC = 35.5%.
# MT50-Conditioned: Ours (Deep) = 61.0% vs MT-MH-SAC = 34.2%.
# With 1× parameter budget vs baseline's 1.2×:
#   MT-MH-SAC-5-Wide (4.2× params) = 50.3%; Ours (Deep, 1×) = 60.0% (§5.5 Table 2).
# Deeper modularization (L=4, n=4) helps for MT50; shallower (L=2, n=2) is better for MT10.

@dataclass
class MetaWorldResults:
    """§5.4: soft modularization success rates on Meta-World benchmarks."""
    mt10_fixed_ours_shallow:   float = 0.870   # Ours (Shallow), 87.0%
    mt10_cond_ours_shallow:    float = 0.718   # Ours (Shallow), 71.8%
    mt50_fixed_ours_deep:      float = 0.600   # Ours (Deep), 60.0%
    mt50_cond_ours_deep:       float = 0.610   # Ours (Deep), 61.0%
    mt50_fixed_mt_mh_sac:      float = 0.355   # multi-head SAC baseline
    sample_efficiency_note:    str   = (
        "our method converges with 15M (MT10) and 50M (MT50) samples; "
        "MT-MH-SAC baselines require 20M and 100M respectively"
    )


# ── t-SNE visualization of routing paths ──────────────────────────────────────
# §5.3: routing probability vectors p^l from all layers are concatenated into a
# (L-1) * n^2 = 48-dimensional vector per step.
# t-SNE of these vectors shows clear task clusters:
# tasks with similar structure (drawer-open / drawer-close) cluster together,
# revealing that the routing network discovers task similarity automatically.

@dataclass
class RoutingVisualizationFindings:
    """§5.3: qualitative analysis of routing network behavior after training."""
    routing_path_dim:   int = 48   # (L-1) * n^2 = 3 * 16 for L=4, n=4
    cluster_separation: str = "clear boundaries between different tasks in t-SNE"
    similar_tasks_note: str = (
        "tasks sharing structure (drawer-open and drawer-close; "
        "window-open and window-close) cluster nearby in routing space"
    )
    skill_reuse:        str = "same module connections appear for structurally similar tasks"


# ── Network variants ──────────────────────────────────────────────────────────
# §5.2: two depth configurations evaluated, same parameter count:
# Shallow: L=2 module layers, n=2 modules per layer, d=256 per module.
# Deep:    L=4 module layers, n=4 modules per layer, d=128 per module.
# Insight: deep topology provides more routing choices → less inter-task interference for MT50;
#          shallow topology allows better information sharing → better for MT10.

@dataclass
class NetworkConfig:
    """§5.2: soft modularization network configuration."""
    n_module_layers:    int       # L — number of module layers in base policy network
    modules_per_layer:  int       # n — number of modules per layer
    module_output_dim:  int       # d — output dimension of each module
    state_input_dim:    int = 39  # default for Meta-World
    task_embed_dim:     int = 50  # one-hot over 50 tasks (MT50)

    @property
    def routing_layers(self) -> int:
        """Routing network has L-1 layers to produce probabilities for L-1 transitions."""
        return self.n_module_layers - 1

    @property
    def routing_prob_dim(self) -> int:
        """Each routing layer outputs p ∈ ℝ^{n×n}."""
        return self.modules_per_layer ** 2


SHALLOW = NetworkConfig(n_module_layers=2, modules_per_layer=2, module_output_dim=256)
DEEP    = NetworkConfig(n_module_layers=4, modules_per_layer=4, module_output_dim=128)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_routing_probs_row_sum() -> None:
    # §4.1 Eq. (7): routing probabilities must sum to 1 along columns (j-axis)
    state = np.random.randn(64)
    task  = np.random.randn(64)
    probs = routing_probabilities(state, task, n_modules=4)
    assert probs.shape == (4, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)   # row-wise softmax


def test_example_soft_module_forward() -> None:
    # §4.1 Eq. (8): weighted combination of module outputs
    n, d = 2, 8
    inputs  = [np.random.randn(d) for _ in range(n)]
    weights = [np.random.randn(d, d) * 0.1 for _ in range(n)]
    probs   = np.array([[0.8, 0.2], [0.3, 0.7]])   # routing probs for layer l
    outputs = soft_module_forward(inputs, weights, probs)
    assert len(outputs) == n
    assert outputs[0].shape == (d,)


def test_example_task_weights() -> None:
    # §4.2 Eq. (10): tasks with lower α (higher confidence) get larger weight
    alphas = np.array([0.1, 1.0, 2.0])   # task 0 is most confident
    w = task_weights_from_temperatures(alphas)
    assert abs(w.sum() - 1.0) < 1e-6
    assert w[0] > w[1] > w[2]   # higher temperature → lower weight


def test_example_depth_vs_shallow() -> None:
    # §5.2: deep config has more routing layers; same parameter budget
    assert DEEP.routing_layers > SHALLOW.routing_layers
    assert DEEP.routing_prob_dim > SHALLOW.routing_prob_dim
    # deep: 4 × 4^2 = 64 total routing weights per routing layer
    # shallow: 2 × 2^2 = 8 total routing weights per routing layer
    assert DEEP.routing_prob_dim == 16
    assert SHALLOW.routing_prob_dim == 4


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SAC objective derivations (§3.1) — standard SAC; soft modularization is
#            architecture-agnostic; SAC is used as the backbone optimizer
# uncovered: Q-function modularization — follows identical soft modularization
#            structure as the policy network but initialized and trained independently (§4.1)
# uncovered: network capacity ablation table (§5.5) — shows performance saturates
#            for baselines at 3.3× parameters; their specific layer/unit configs
# uncovered: single-task comparison details (§5.6) — 71.8% (ours) vs 78.5%
#            (independent per-task SAC), showing multi-task training closes the gap
# uncovered: Mixture of Experts degeneration analysis (§5.4) — explains why MoE
#            collapses to MT-SAC on small task sets; key distinction from soft modularization
