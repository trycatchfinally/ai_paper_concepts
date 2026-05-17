"""
Teh et al. (2017) — "Distral: Robust Multitask Reinforcement Learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any, Callable
import numpy as np


# ── Core idea: shared distilled policy ────────────────────────────────────────
# §2: Distral = DIStill & TRAnsfer Learning.
# Key innovation: instead of sharing network *parameters*, share a "distilled" policy
# π_0 that captures common behaviour across tasks.
# Each task-specific policy π_i is regularized to stay close to π_0 via KL divergence.

@dataclass
class TaskSpec:
    task_id:    int
    reward_fn:  Callable[[str, str], float]    # R_i(s, a)
    transition: Callable[[str, str], str]      # p_i(s'|s, a)


@dataclass
class DistralConfig:
    """Hyperparameters controlling the Distral objective (§2.1 Eq. 1)."""
    n_tasks:   int
    gamma:     float = 0.99     # discount factor
    c_kl:      float = 1.0      # KL regularization coefficient (strength of transfer)
    c_ent:     float = 0.1      # entropy regularization coefficient (exploration control)

    @property
    def alpha(self) -> float:
        """α = c_KL / (c_KL + c_Ent); controls relative weight of KL vs. entropy (§2.1)."""
        return self.c_kl / (self.c_kl + self.c_ent)

    @property
    def beta(self) -> float:
        """β = 1 / (c_KL + c_Ent); inverse temperature of the resulting Boltzmann policy (§2.2)."""
        return 1.0 / (self.c_kl + self.c_ent)


# ── Joint objective ────────────────────────────────────────────────────────────
# §2.1 Eq. 1: maximize over all task policies π_i and distilled policy π_0:
#   Σ_i [ E_{π_i}[Σ_t γ^t R_i(a_t,s_t)]
#         - c_KL * E_{π_i}[Σ_t γ^t log(π_i(a_t|s_t) / π_0(a_t|s_t))]
#         + c_Ent * E_{π_i}[Σ_t γ^t H(π_i(·|s_t))]  ]
#
# This can be rewritten with regularized reward:
#   R'_i(a,s) = R_i(a,s) + (α/β) log π_0(a|s)
# where π_0 acts as a reward-shaping bonus encouraging actions likely under the distilled policy.

def regularized_reward(
    base_reward: float,
    log_pi0:     float,     # log π_0(a|s)
    alpha:       float,
    beta:        float,
) -> float:
    """R'_i(a,s) = R_i(a,s) + (α/β) log π_0(a|s) — §2.2 rewritten objective."""
    return base_reward + (alpha / beta) * log_pi0


# ── Soft Q-learning / G-learning ──────────────────────────────────────────────
# §2.2: with π_0 fixed, the per-task objective decomposes into independent
# soft Q-learning (aka G-learning) problems with softened Bellman updates:
#   V_i(s) = (1/β) log Σ_a π_0(a|s)^α exp(β Q_i(a,s))
#   Q_i(a,s) = R'_i(a,s) + γ E_{s'}[V_i(s')]
#
# The optimal task policy is Boltzmann at inverse temperature β:
#   π_i(a|s) = π_0(a|s)^α exp(β A_i(a,s)) / Z_i(s)
# where A_i(a,s) = Q_i(a,s) - V_i(s) is the softened advantage.

def soft_value(
    q_values: np.ndarray,   # Q_i(a, s) for all actions
    log_pi0:  np.ndarray,   # log π_0(a|s) for all actions
    alpha:    float,
    beta:     float,
) -> float:
    """Soft state value V_i(s) under Distral objective (§2.2 soft Bellman update)."""
    # V_i(s) = (1/β) log Σ_a exp(β Q_i(a,s) + α log π_0(a|s))
    log_weights = beta * q_values + alpha * log_pi0
    log_weights -= log_weights.max()   # numerical stability
    return float((1.0 / beta) * np.log(np.sum(np.exp(log_weights))) + log_weights.max() / beta)


def boltzmann_task_policy(
    q_values: np.ndarray,
    log_pi0:  np.ndarray,
    alpha:    float,
    beta:     float,
) -> np.ndarray:
    """Optimal task policy π_i: Boltzmann at temperature β, shaped by π_0^α (§2.2)."""
    log_unnorm = beta * q_values + alpha * log_pi0
    log_unnorm -= log_unnorm.max()
    probs = np.exp(log_unnorm)
    result: np.ndarray[Any, np.dtype[Any]] = probs / probs.sum()
    return result


# ── Distillation: updating the shared policy ──────────────────────────────────
# §2.2: π_0 is updated by maximum likelihood on the mixture of task-policy distributions.
# Terms in the objective depending on π_0:
#   Σ_i E_{π_i}[Σ_t γ^t α log π_0(a_t|s_t)]
# → distillation: fit π_0 to the centroid of task policies in policy space (not param space).
# Optimal π_0(a|s) ∝ Σ_i w_i π_i(a|s)  (weighted mixture of task policies).

def distillation_update(
    task_probs:   list[np.ndarray],   # π_i(a|s) for each task, for a batch of (s,a) pairs
    weights:      list[float] | None = None,  # per-task importance weights (default uniform)
) -> np.ndarray:
    """Update distilled policy π_0 as weighted centroid of task policies (§2.2)."""
    if weights is None:
        weights = [1.0 / len(task_probs)] * len(task_probs)
    centroid_arr: np.ndarray[Any, np.dtype[Any]] = sum(  # type: ignore[assignment]
        w * p for w, p in zip(weights, task_probs)
    )
    result: np.ndarray[Any, np.dtype[Any]] = centroid_arr / centroid_arr.sum()
    return result          # normalize (should already sum to 1)


# ── Two-column architecture ────────────────────────────────────────────────────
# §2.3 §3 Table 1: parameterize task policy as sum of distilled policy logits and
# task-specific advantage logits.
#   π_i(a|s) ∝ π_0(a|s)^α * exp(β * Â_i(a,s))
# Two-column = one shared network column (produces π_0) + one task-specific column (Â_i).
# Policy gradient propagates through BOTH columns → faster transfer than 1-column.

@dataclass
class TwoColumnPolicy:
    """
    §2.3 parameterization: task policy uses shared column for π_0 and per-task for Â_i.
    Combined logits: log π_i(a|s) ∝ α * log π̂_0(a|s; θ_0) + β * Â_i(a|s; θ_i)
    """
    shared_logit_fn:    Callable[[np.ndarray], np.ndarray]   # θ_0 → log π̂_0 logits
    task_advantage_fn:  Callable[[np.ndarray], np.ndarray]   # θ_i → Â_i logits
    alpha:              float
    beta:               float

    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        log_pi0   = self.shared_logit_fn(state)               # log π̂_0(a|s; θ_0)
        advantage = self.task_advantage_fn(state)              # β * Â_i(a|s; θ_i)
        combined  = self.alpha * log_pi0 + self.beta * advantage
        combined -= combined.max()
        probs     = np.exp(combined)
        result: np.ndarray[Any, np.dtype[Any]] = probs / probs.sum()
        return result


# ── Policy gradient for two-column Distral ────────────────────────────────────
# §2.3 Eqs. (5)–(6): gradients with regularized returns.
# Regularized reward: R^reg_i(a,s) = R_i(a,s) + (α/β) log π̂_0(a|s) - (1/β) log π̂_i(a|s)
#
# Gradient for θ_i (task-specific): standard PG with regularized returns.
# Gradient for θ_0 (shared): PG term + distillation term that drives π_0 toward centroid.
# The second term in ∇θ_0: E[Σ_t γ^t ∇θ_0 log π̂_0(a_t|s_t)] makes π_0 centroid of π_i.

def regularized_return(
    rewards:      list[float],
    log_pi0_seq:  list[float],    # log π̂_0(a_t|s_t) along trajectory
    log_pii_seq:  list[float],    # log π̂_i(a_t|s_t) along trajectory
    alpha:        float,
    beta:         float,
    gamma:        float,
) -> list[float]:
    """
    Compute per-step regularized returns R^reg_i (§2.3) for policy gradient.
    Entropy bonus -log π̂_i encourages exploration; KL bonus (α/β) log π̂_0 anchors to π_0.
    """
    reg_rewards = [
        r + (alpha / beta) * lp0 - (1.0 / beta) * lpi
        for r, lp0, lpi in zip(rewards, log_pi0_seq, log_pii_seq)
    ]
    # Compute discounted returns
    T       = len(reg_rewards)
    returns = [0.0] * T
    running = 0.0
    for t in range(T - 1, -1, -1):
        running    = reg_rewards[t] + gamma * running
        returns[t] = running
    return returns


# ── Alternating optimization variants ─────────────────────────────────────────
# §3 Table 1: four instantiations differ on (α choice) × (1col vs 2col architecture).
# KL_1col (α=1): only KL regularization, 1 column → resembles policy distillation.
# KL+ent_1col (α=0.5): both KL and entropy, 1 column.
# KL_2col (α=1): KL only, 2 columns.
# KL+ent_2col (α=0.5): both, 2 columns — empirically most robust (§4).

class AlgoVariant:
    KL_1COL    = "KL_1col"       # α=1.0, single shared network column
    KL_ENT_1COL= "KL+ent_1col"  # α=0.5, single column
    KL_2COL    = "KL_2col"       # α=1.0, two-column architecture
    KL_ENT_2COL= "KL+ent_2col"  # α=0.5, two-column — best overall (§4)


# ── Entropy regularization role ───────────────────────────────────────────────
# §2.2: if α<1, even when π_0=π_i (KL=0), the objective still has entropy term.
# → task policies cannot turn greedy; prevents premature convergence of easy tasks
#   from locking in a greedy distilled policy that prevents harder tasks from exploring.
# Without entropy (α=1): early easy-task convergence can block exploration of harder tasks.

@dataclass
class EntropyRegularizationRole:
    """Illustrates the purpose of c_Ent > 0 in Distral (§2.2 discussion)."""
    c_ent:       float     # if 0.0: no entropy → risk of premature greedy convergence
    note: str = (
        "c_Ent > 0 prevents the distilled policy from collapsing to a greedy policy "
        "when one task is solved early, which would block exploration of harder tasks."
    )


# ── EM analogy ────────────────────────────────────────────────────────────────
# §2.3: alternating optimization resembles Expectation-Maximization (EM).
# π_0 plays the role of *parameters*; π_i plays the role of *posterior distributions*.
# E-step: optimize π_i given fixed π_0.
# M-step: optimize π_0 given fixed π_i (distillation = ML estimation of centroid).

@dataclass
class DistralEMAnalogy:
    """§2.3: Distral's alternating optimization ~ EM for latent variable models."""
    e_step: str = "optimize task policies π_i given fixed distilled policy π_0"
    m_step: str = "update π_0 by distilling (ML centroid) from task policies π_i"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_distral_config_properties() -> None:
    # §2.1: α and β derived from c_KL and c_Ent
    cfg = DistralConfig(n_tasks=4, c_kl=1.0, c_ent=0.5)
    assert abs(cfg.alpha - (1.0 / 1.5)) < 1e-9
    assert abs(cfg.beta  - (1.0 / 1.5)) < 1e-9


def test_example_regularized_reward() -> None:
    # §2.2: reward shaping by log π_0 guides task policies toward common behavior
    r   = 1.0
    lp0 = -0.5   # log π_0(a|s) for chosen action (negative = low π_0 probability)
    rew = regularized_reward(r, lp0, alpha=0.5, beta=0.67)
    # low π_0 probability penalizes actions not in distilled repertoire
    assert rew < r


def test_example_soft_value() -> None:
    # §2.2: softened Bellman update for V_i(s) uses π_0 as prior
    q  = np.array([1.0, 2.0, 0.5])
    lp = np.array([-0.3, -1.2, -0.1])   # log π_0; uniform would be log(1/3) each
    v  = soft_value(q, lp, alpha=0.5, beta=2.0)
    assert isinstance(v, float)


def test_example_distillation_update() -> None:
    # §2.2: π_0 is updated to be the (weighted) centroid of task policies
    pi_1 = np.array([0.7, 0.2, 0.1])
    pi_2 = np.array([0.1, 0.3, 0.6])
    pi_0 = distillation_update([pi_1, pi_2])
    assert abs(pi_0.sum() - 1.0) < 1e-6
    # centroid should be element-wise between the two policies
    assert abs(pi_0[0] - 0.4) < 1e-6
    assert abs(pi_0[2] - 0.35) < 1e-6


def test_example_two_column_policy() -> None:
    # §2.3: two-column architecture combines shared π_0 with task-specific advantage
    policy = TwoColumnPolicy(
        shared_logit_fn   = lambda s: np.array([0.0, 0.5, -0.5]),
        task_advantage_fn = lambda s: np.array([1.0, -0.5, 0.0]),
        alpha = 0.5,
        beta  = 2.0,
    )
    state  = np.zeros(4)
    probs  = policy.get_action_probs(state)
    assert abs(probs.sum() - 1.0) < 1e-6


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full A3C implementation details — standard algorithm; Distral adds
#            regularized returns on top; the A3C mechanics are not Distral's contribution
# uncovered: distributed training with 32 workers per task (§4 experimental setup)
#            — engineering infrastructure, not a conceptual contribution
# uncovered: grid world soft Q-learning demonstration (§4.1) — motivating example,
#            fully captured by the soft_value and regularized_reward concepts above
# uncovered: ADMM / EASGD analogy (§2.3) — Distral operates in *policy* space, not
#            parameter space; this distinction is prose, not an additional structure to model
