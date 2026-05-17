"""
Ghosh, Singh, Rajeswaran, Kumar, Levine (2017) — "Divide-and-Conquer Reinforcement Learning"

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


# ── Core motivation: high-variance initial state distributions ────────────────
# §1: tasks with a wide stochastic initial state distribution produce
# high-variance policy gradient estimates, making direct optimization difficult.
# DnC decomposes the distribution into "slices" (contexts ω_i),
# trains local policies π_i on each slice, then merges into a global policy π_c.

@dataclass
class ContextualMDP:
    """
    §3: MDP augmented with a context variable ω that conditions the initial state.
    M = (S, A, P, r, ρ) where ρ: Ω × S → ℝ+ is a joint distribution over contexts
    and initial states.  Each context ω_i defines a "slice" of the initial state space.
    """
    state_dim:   int
    action_dim:  int
    n_contexts:  int               # K — number of slices (paper uses K=4 empirically)
    context_ids: list[int]         # {ω_1, …, ω_K}
    reward_fn:   Callable[[np.ndarray, np.ndarray], float]   # r: S × A → ℝ


# ── k-means partition of initial state space ───────────────────────────────────
# §4 App. B: sample 10,000 initial states, run k-means clustering to produce
# K cluster centers (c_i).  Context assignment: ω = argmin_i ||c_i - s_0||^2

def partition_initial_states(
    initial_states: np.ndarray,   # shape (N, D) — sampled initial states
    k:              int = 4,      # number of contexts (slices)
) -> tuple[np.ndarray, Callable[[np.ndarray], int]]:
    """
    Partition initial states via k-means clustering (§4 / App. B).
    Returns cluster centers and an assignment function.
    """
    from typing import cast
    # Stub: in practice uses scipy or sklearn k-means
    centers = initial_states[:k]   # placeholder; real impl iterates to convergence

    def assign_context(s0: np.ndarray) -> int:
        """Context assignment: ω_i = argmin_i ||c_i - s_0||^2"""
        dists = np.array([np.sum((c - s0) ** 2) for c in centers])
        return int(np.argmin(dists))

    return centers, assign_context


# ── Augmented MDP and context-restricted MDPs ─────────────────────────────────
# §3: augmented MDP M̃ = (S × Ω, A, P, r, ρ) — trajectory includes context in state.
# Context-restricted MDP M_{ω_i}: initial state distribution fixed to ρ(s | ω_i).
# Key insight: optimal policy in M̃ decomposes into local policies π_i for each M_{ω_i}.

@dataclass
class LocalPolicy:
    """
    §3: context-specific policy π_i trained on the context-restricted MDP M_{ω_i}.
    At convergence, local policies generalize across contexts via KL constraints.
    """
    context_id:  int
    get_action:  Callable[[np.ndarray], np.ndarray]   # state → action distribution mean

@dataclass
class GlobalPolicy:
    """
    §3: central policy π_c for the original MDP (no context conditioning).
    π_c(s, a) = Σ_{ω} p(ω|s) * π_ω(s, a)  — where p(ω|s) is a belief over context.
    Obtained by distilling the ensemble of local policies.
    """
    get_action: Callable[[np.ndarray], np.ndarray]   # state → action distribution mean


# ── Pairwise KL objective ─────────────────────────────────────────────────────
# §3 Eq. 3: to encourage global coherence, penalize KL divergence between all pairs
# of local policies.
# Objective: max η(π) - α * E_π[D_KL(π || π_c)]
# Bound (Jensen): this reduces to minimizing pairwise KL terms between local policies
# evaluated on each context's trajectory data.
#
# §3 surrogate loss for π_i incorporates KL penalties from all other contexts j≠i:
#   L_i(θ_i) = surrogate_TRPO(π_i) - α * Σ_{j≠i} E_{τ_j}[D_KL(π_j || π_i)]

def pairwise_kl_divergence(
    pi_i_logprobs: np.ndarray,   # log π_i(a|s) for actions drawn from context i
    pi_j_logprobs: np.ndarray,   # log π_j(a|s) for same actions under policy j
) -> float:
    """KL(π_j || π_i) = E_{a~π_j}[log π_j(a|s) - log π_i(a|s)] (§3 Eq. 3 penalty term)."""
    # Using the identity: KL(p||q) = E_p[log p - log q]
    return float(np.mean(pi_j_logprobs - pi_i_logprobs))


# ── TRPO surrogate loss ───────────────────────────────────────────────────────
# §4: DnC builds on TRPO (Trust Region Policy Optimization) for each local policy.
# TRPO constrains the KL divergence from the old policy at each update step:
#   max L̃(π) s.t. E[D_KL(π_old || π)] ≤ δ
# DnC adds pairwise KL penalties to this surrogate.

@dataclass
class TRPOConfig:
    """Configuration for TRPO used as the base optimizer in DnC (§4)."""
    kl_threshold: float = 0.01    # δ — maximum mean KL divergence per step
    cg_iters:     int   = 10      # conjugate gradient iterations
    damping:      float = 0.1     # Fisher-vector product damping


# ── DnC algorithm (iterative distillation) ───────────────────────────────────
# §4 Algorithm (pseudocode): iterate until convergence:
#   1. Collect trajectories τ_i from each context-restricted MDP M_{ω_i} using π_i.
#   2. Update each local policy π_i using TRPO + pairwise KL penalties.
#   3. Every R iterations: distill local policies into π_c by supervised learning.
#   4. Re-initialize local policies to π_c.
#   5. If π_c performs well enough on full MDP, stop; else repeat from π_c.

@dataclass
class DnCAlgorithm:
    contexts:          list[int]      # context IDs {ω_1, …, ω_K}
    alpha:             float          # KL penalty hyperparameter
    distill_every:     int = 100      # R — distillation period (iterations)
    trpo_config:       TRPOConfig = field(default_factory=TRPOConfig)

    def distill_into_global(
        self,
        local_policies: list[LocalPolicy],
        states:         np.ndarray,   # states sampled from all contexts
        actions:        np.ndarray,   # actions sampled from local policies
    ) -> GlobalPolicy:
        """
        §4: distillation step — fit π_c to maximize log-likelihood of local policy actions.
        MLE problem: min_θ_c -Σ_i Σ_{τ_i} log π_c(a_t | s_t)
        """
        # Stub: in practice trains π_c via supervised learning on (state, action) pairs
        return GlobalPolicy(get_action=lambda s: np.zeros(2))


# ── Comparison to Distral ─────────────────────────────────────────────────────
# §2 (Related Work): DnC resembles Distral but with key differences:
# - DnC constrains local policies *pairwise* against each other;
#   Distral constrains each task policy against a single central policy π_0.
# - DnC distills every R iterations and *resets* local policies to π_c;
#   Distral continuously uses π_0 as a KL regularizer during training.
# - DnC uses neural network local policies (not tabular, unlike Distral's grid-world tests).

@dataclass
class DnCvDistralComparison:
    dnc_coupling:     str = "pairwise KL between all local policies"
    distral_coupling: str = "KL from each task policy to shared distilled policy π_0"
    dnc_reset:        str = "local policies periodically re-initialized to π_c"
    distral_reset:    str = "continuous KL penalty; no explicit reset"


# ── Centralized DnC (oracle ablation) ────────────────────────────────────────
# §4 App. D: variant that uses a single global policy to constrain locals (like Distral)
# instead of pairwise constraints.  Paper shows pairwise KL outperforms centralized.
# Centralized DnC ≈ Distral objective but with periodic distillation resets.

@dataclass
class CentralizedDnC:
    """
    §4: ablation — constrains each local π_i against global π_c at every step
    (not pairwise, not periodic reset).  Equivalent to Distral but with TRPO base.
    Underperforms full DnC on picking and lobbing tasks.
    """
    global_policy: GlobalPolicy


# ── Without KL ablation ───────────────────────────────────────────────────────
# §4: DnC without KL constraints reduces to training TRPO on each context independently,
# then distilling every R iterations.  No information shared except through distillation.
# Shows that KL constraints between local policies are crucial for performance.


# ── Gaussian stochastic policy ─────────────────────────────────────────────────
# App. A: local policies parameterized as π_θ(a|s) ~ N(μ_θ(s), Σ_θ).
# μ_θ(s): 3-hidden-layer MLP with 150/100/50 units.
# Σ: learned diagonal covariance, initialized to identity.

@dataclass
class GaussianPolicy:
    """Stochastic policy π_θ(a|s) = N(μ_θ(s), Σ_θ) used in DnC experiments (App. A)."""
    hidden_sizes:   list[int] = field(default_factory=lambda: [150, 100, 50])
    action_dim:     int = 7             # Jaco arm: 7 DoF torque control
    log_std:        np.ndarray = field(default_factory=lambda: np.zeros(7))  # log σ

    def sample(self, mean: np.ndarray) -> np.ndarray:
        """Sample action from Gaussian policy."""
        std = np.exp(self.log_std)
        result: np.ndarray[Any, np.dtype[Any]] = mean + std * np.random.randn(*mean.shape)
        return result


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_partition_initial_states() -> None:
    # §4 App. B: partition 1000 initial states into 4 contexts via k-means
    states   = np.random.randn(1000, 6)   # 6D state (e.g. box position + velocity)
    centers, assign = partition_initial_states(states, k=4)
    assert centers.shape == (4, 6)
    # every state should be assigned a valid context
    for s in states[:10]:
        ctx = assign(s)
        assert 0 <= ctx < 4


def test_example_pairwise_kl() -> None:
    # §3: pairwise KL between local policies; encourages policies not to diverge
    n_samples = 100
    # simulate log probabilities from two Gaussian policies
    log_pi_i = -0.5 * np.random.randn(n_samples)   # log probs under policy i
    log_pi_j = -0.5 * np.random.randn(n_samples)   # log probs under policy j
    kl = pairwise_kl_divergence(log_pi_i, log_pi_j)
    assert isinstance(kl, float)


def test_example_dnc_algorithm_distill() -> None:
    # §4: distillation step merges local policies into global policy
    local_policies = [
        LocalPolicy(context_id=i, get_action=lambda s: np.zeros(7))
        for i in range(4)
    ]
    algo = DnCAlgorithm(contexts=[0, 1, 2, 3], alpha=0.1)
    states  = np.random.randn(200, 10)
    actions = np.random.randn(200, 7)
    pi_c    = algo.distill_into_global(local_policies, states, actions)
    assert callable(pi_c.get_action)


def test_example_gaussian_policy_sample() -> None:
    # App. A: stochastic Gaussian policy samples continuous actions with exploration
    policy = GaussianPolicy(action_dim=7)
    mean   = np.zeros(7)
    action = policy.sample(mean)
    assert action.shape == (7,)
    # action should differ from mean due to Gaussian noise
    assert not np.allclose(action, mean)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: TRPO conjugate gradient implementation — standard algorithm; DnC
#            uses it as a subroutine without modification
# uncovered: MuJoCo task reward functions (picking, lobbing, catching, ant, stairs)
#            — environment-specific engineering, not DnC's conceptual contribution
# uncovered: oracle ensemble ablation (App. D) — evaluation only; shows distillation
#            loses minimal information vs. keeping the ensemble
# uncovered: context count sensitivity analysis (k=2,4,8) — empirical finding that
#            k=4 is best; trade-off between gradient noise reduction and info sharing
