"""
Bellemare et al. (2016) — "Unifying Count-Based Exploration and Intrinsic Motivation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Protocol


# ── Problem Setting ───────────────────────────────────────────────────────────
# Paper §1: exploration in non-tabular RL where states are rarely revisited.
# Visit count N_n(x) is almost always 0 in large/continuous state spaces.
# Need a quantity that *generalizes* across states the way counts generalize
# in the tabular case.

# Tabular exploration bonus: i_t = 1/sqrt(N_n(s))  (MBIE-EB; paper §1 eq. 1)
def tabular_bonus(visit_count: int) -> float:
    """Exploration bonus for tabular case (paper §1). Undefined when count = 0."""
    if visit_count <= 0:
        return float("inf")   # never-visited state: infinite bonus
    return 1.0 / math.sqrt(visit_count)


# ── Density Model ─────────────────────────────────────────────────────────────
# Paper §2: a density model ρ over X assumes states are independently distributed.
# ρ_n(x) = probability assigned to state x after seeing n-length history x_{1:n}.
# Differs from a forward model: no temporal structure required.
# The empirical distribution μ_n(x) = N_n(x)/n is itself a density model.

class DensityModel(Protocol):
    """
    A sequential density model ρ over a state space X (paper §2).
    For each prefix x_{1:n}, provides P(X_{n+1} = x | x_{1:n}).
    """

    def probability(self, state: str) -> float:
        """ρ_n(x): probability of state x under current model (before seeing x again)."""
        ...

    def update(self, state: str) -> None:
        """Observe state x and update the model; now ρ_{n+1} is available."""
        ...

    def recoding_probability(self, state: str) -> float:
        """ρ'_n(x): probability assigned after *one* hypothetical new occurrence of x (paper §2)."""
        ...


# ── Empirical Density Model ───────────────────────────────────────────────────
# The empirical distribution μ_n is the simplest density model.
# With μ_n: pseudo-count exactly equals true visit count (paper §3).

@dataclass
class EmpiricalDensityModel:
    """μ_n: empirical distribution over states (paper §2)."""
    counts: dict[str, int] = field(default_factory=dict)
    n:      int            = 0

    def probability(self, state: str) -> float:
        """μ_n(x) = N_n(x) / n. Returns 0 for unseen states."""
        if self.n == 0:
            return 0.0
        return self.counts.get(state, 0) / self.n

    def update(self, state: str) -> None:
        self.counts[state] = self.counts.get(state, 0) + 1
        self.n            += 1

    def recoding_probability(self, state: str) -> float:
        """μ'_n(x) = (N_n(x) + 1) / (n + 1): after one hypothetical new observation."""
        return (self.counts.get(state, 0) + 1) / (self.n + 1)


# ── Pseudo-Count and Pseudo-Count Total ──────────────────────────────────────
# Paper §3 (core contribution): derive pseudo-counts from ANY density model ρ.
# Two unknowns: N̂_n(x) (pseudo-count) and n̂ (pseudo-count total).
# Two constraints (paper §3 eq. 4-5):
#   ρ_n(x)  = N̂_n(x) / n̂           (current probability)
#   ρ'_n(x) = (N̂_n(x) + 1) / (n̂ + 1)  (probability after one more occurrence)
# Solving the linear system yields (paper §3 eq. 6):

def pseudo_count(rho_n: float, rho_prime_n: float) -> float:
    """
    N̂_n(x): pseudo-count derived from a density model (paper §3 eq. 6).
    Generalizes true visit counts to non-tabular settings.
    When ρ = μ (empirical), pseudo-count = true count.
    When ρ generalizes across states, pseudo-count > 0 for unvisited-but-similar states.
    """
    if rho_prime_n == rho_n:
        return float("inf")   # model's prediction unchanged = already seen ∞ times
    if rho_prime_n < rho_n:
        raise ValueError("density model is not learning-positive")
    # Solving: rho_n = N / n, rho_prime = (N+1)/(n+1)
    # → N̂ = rho_n(1 - rho_prime_n) / (rho_prime_n - rho_n)
    return rho_n * (1.0 - rho_prime_n) / (rho_prime_n - rho_n)


def pseudo_count_total(rho_n: float, rho_prime_n: float) -> float:
    """
    n̂: total pseudo-count (paper §3 eq. 6).
    n̂ = (rho_n(1 - rho_prime_n)) / (rho_prime_n - rho_n)^-1 * rho_n
       = rho_n * (1 - rho_prime_n) / (rho_prime_n - rho_n) / rho_n
       = (1 - rho_prime_n) / (rho_prime_n - rho_n) * rho_n / rho_n
    Simplified form: n̂ = N̂ / rho_n (from ρ_n = N̂/n̂).
    """
    N_hat = pseudo_count(rho_n, rho_prime_n)
    if rho_n == 0.0:
        return float("inf")
    return N_hat / rho_n


# ── Learning-Positive Density Model ──────────────────────────────────────────
# Paper §3 Definition 1: ρ is learning-positive if ρ'_n(x) ≥ ρ_n(x) for all x.
# This ensures N̂_n(x) ≥ 0 (pseudo-counts are non-negative).

def is_learning_positive(rho_n: float, rho_prime_n: float) -> bool:
    """Check if the density model satisfies the learning-positive condition (§3 Def. 1)."""
    return rho_prime_n >= rho_n


# ── Exploration Bonus ─────────────────────────────────────────────────────────
# Paper §3: transform pseudo-counts into exploration bonus r^+(x) ∝ N̂_n(x)^{-1/2}.
# This mimics MBIE-EB (paper §1) in the non-tabular case.

def pseudo_count_bonus(rho_n: float, rho_prime_n: float, beta: float = 1.0) -> float:
    """
    r^+(x) = β / sqrt(N̂_n(x) + 0.01): exploration bonus from pseudo-count (§3).
    Added to extrinsic reward: r_total = r_ext + r^+(x).
    Small ε = 0.01 avoids division by zero for truly novel states.
    """
    N_hat = pseudo_count(rho_n, rho_prime_n)
    return beta / math.sqrt(N_hat + 0.01)


# ── Connection to Information Gain ────────────────────────────────────────────
# Paper §4: information gain as learning progress (Kullback-Leibler divergence).
# Paper shows pseudo-counts are related to a variant of compression progress
# (called "prediction gain" PG_n(x)) and information gain IG_n(x).
# The relationship: PG_n(x) ≈ log(N̂_n(x) + 1) - log(N̂_n(x))  ≈ 1/N̂_n(x).

def prediction_gain(rho_n: float, rho_prime_n: float) -> float:
    """
    PG_n(x) = log ρ'_n(x) - log ρ_n(x): prediction gain from observing x (paper §4).
    A.k.a. Schmidhuber's 'compression progress' variant.
    Positive when the model becomes more confident about x after seeing it.
    """
    if rho_n <= 0.0:
        return float("inf")
    return math.log(rho_prime_n) - math.log(rho_n)


# ── Augmented Bellman Equation ────────────────────────────────────────────────
# Paper §1 eq. 1: MBIE-EB solves augmented Bellman equation.
# Q(s, a) = R̂(s,a) + β/sqrt(N(s,a)) + γ Σ_{s'} P̂(s'|s,a) max_{a'} Q(s',a')

@dataclass
class BellmanState:
    """State in the augmented Bellman equation (paper §1)."""
    state:  str
    action: str
    count:  int   # N(s,a) or pseudo-count equivalent

    def exploration_bonus(self, beta: float = 1.0) -> float:
        """β/sqrt(N(s,a)): tabular exploration bonus added to empirical reward."""
        return tabular_bonus(self.count) * beta


# ── Full Reward Signal ─────────────────────────────────────────────────────────
# Paper §3: total reward = extrinsic reward + exploration bonus from pseudo-count.

def augmented_reward(
    r_ext:        float,
    rho_n:        float,
    rho_prime_n:  float,
    beta:         float = 0.05,   # paper uses a small β to balance exploration
) -> float:
    """
    r_total = r_ext + β/sqrt(N̂_n(x)): augmented reward for non-tabular RL (§3).
    At convergence (very large N̂), bonus vanishes and agent exploits learned policy.
    """
    return r_ext + pseudo_count_bonus(rho_n, rho_prime_n, beta)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_empirical_equals_true_count() -> None:
    # When ρ = μ (empirical), pseudo-count = true visit count (paper §3 claim)
    model = EmpiricalDensityModel()
    for _ in range(10):
        model.update("state_A")
    rho_n       = model.probability("state_A")          # 10/10 = 1.0
    rho_prime_n = model.recoding_probability("state_A") # 11/11 = 1.0
    # Both are 1.0 → pseudo-count is ∞ (perfectly modeled state), special case
    # Use a state with partial coverage instead
    model2 = EmpiricalDensityModel()
    for _ in range(5):
        model2.update("A")
    model2.update("B")                # total n=6, N(A)=5, N(B)=1
    rho_a       = model2.probability("A")          # 5/6
    rho_prime_a = model2.recoding_probability("A") # 6/7
    n_hat = pseudo_count(rho_a, rho_prime_a)
    assert abs(n_hat - 5.0) < 0.5   # pseudo-count ≈ true count for A


def test_example_novel_state_gets_high_bonus() -> None:
    # A state with low pseudo-count (novel) gets a higher exploration bonus
    # Simulate a model that assigns low probability to a novel state
    rho_novel    = 0.001   # model barely assigns probability to this state
    rho_prime    = 0.002   # after seeing it once, probability doubles → pseudo-count ≈ 1
    bonus_novel  = pseudo_count_bonus(rho_novel, rho_prime)
    rho_familiar = 0.5     # frequently visited state
    rho_prime_f  = 0.501
    bonus_familiar = pseudo_count_bonus(rho_familiar, rho_prime_f)
    assert bonus_novel > bonus_familiar   # novel → larger bonus


def test_example_prediction_gain_positive() -> None:
    # Prediction gain is positive when model becomes more confident after seeing x
    rho_n       = 0.01   # low initial probability
    rho_prime_n = 0.05   # seeing x raises it significantly
    pg = prediction_gain(rho_n, rho_prime_n)
    assert pg > 0.0


def test_example_augmented_reward() -> None:
    # Exploration bonus vanishes for very frequently visited states
    rho_freq       = 0.9
    rho_prime_freq = 0.901
    bonus_freq     = pseudo_count_bonus(rho_freq, rho_prime_freq)
    rho_rare       = 0.001
    rho_prime_rare = 0.01
    bonus_rare     = pseudo_count_bonus(rho_rare, rho_prime_rare)
    total_rare   = augmented_reward(r_ext=0.0, rho_n=rho_rare,  rho_prime_n=rho_prime_rare)
    total_freq   = augmented_reward(r_ext=0.0, rho_n=rho_freq,  rho_prime_n=rho_prime_freq)
    assert total_rare > total_freq   # novel states get larger augmented reward


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: CTS (Context Tree Switching) density model — specific density model
#            used in the Atari experiments; a sequential compression algorithm
#            from the lossless compression literature; implementation complex
# uncovered: Bayesian exploration bonus negative result (§4) — theoretical result
#            showing Bayesian bonuses have suboptimal frequentist behavior;
#            mathematical argument, not a data structure
# uncovered: experience replay integration (§5) — engineering detail for combining
#            pseudo-count bonuses with replay buffers; orthogonal to core concept
# uncovered: actor-critic integration (§5) — same; specific training setup for A3C
# uncovered: Montezuma's Revenge experiments — empirical validation; the mechanism
#            is fully captured by the pseudo-count formula above
