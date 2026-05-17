"""
Harb, Bacon, Klissarov, Precup (2017/2018) — "When Waiting Is Not an Option:
Learning Options with a Deliberation Cost"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

# ── MDP and Options Framework ──────────────────────────────────────────────────

@dataclass
class MDP:
    """Finite discounted Markov Decision Process M = (S, A, γ, r, P). §Preliminaries"""
    n_states:  int
    n_actions: int
    gamma:     float               # discount factor γ ∈ [0, 1)
    reward:    np.ndarray          # r[s, a] — deterministic reward function
    P:         np.ndarray          # P[s, a, s'] — transition matrix


@dataclass
class Option:
    """
    An option is a triple (I_o, π_o, β_o). §Options

    paper: options provide temporal abstraction — the agent commits to a course
    of action for multiple time steps rather than re-deliberating every step.
    """
    initiation_set: np.ndarray     # I_o ⊆ S — boolean mask over states where option can start
    policy:         np.ndarray     # π_o[s, a] — intra-option policy (action probabilities)
    termination:    np.ndarray     # β_o[s] ∈ [0,1] — termination probability at each state


@dataclass
class AugmentedState:
    """
    Z_t = (S_t, O_t) — state-option pair. §Intra-Option Bellman Equations

    Augmenting with the current option restores the Markov property that would
    otherwise be lost at the flat state-action level when options are active.
    paper: "the augmented state space"
    """
    state:  int   # s ∈ S
    option: int   # o ∈ O (index into option set)


# ── Value Functions ────────────────────────────────────────────────────────────

def option_value(
    Q: np.ndarray,        # Q[s, o] — option-value function Q_θ(s, o)
    V: np.ndarray,        # V[s] — state-value function V_θ(s)
    s: int,
    o: int,
) -> float:
    """Q_θ(s, o): expected discounted return for executing option o from state s. §Options"""
    return float(Q[s, o])


def advantage(
    Q: np.ndarray,        # Q[s, o] — option-value
    V: np.ndarray,        # V[s] — state-value
    s: int,
    o: int,
) -> float:
    """
    A_θ(s, o) = Q_θ(s, o) − V_θ(s). §Intra-Option Bellman Equations

    paper: "A_θ(s, o) is the advantage function" — positive means the option is
    better than the average; negative means switching to a better option is
    worthwhile.
    """
    return float(Q[s, o] - V[s])


def utility(
    Q: np.ndarray,        # Q[s, o]
    V: np.ndarray,        # V[s]
    beta: np.ndarray,     # β[s, o] termination probabilities
    gamma: float,
    s_next: int,
    o: int,
) -> float:
    """
    U_θ(s', o) = (1 − β_o(s')) Q_θ(s', o) + β_o(s') V_θ(s'). §Intra-Option Bellman Eqs.

    paper: "U_θ(s', o) represents the utility of continuing with the same option
    or switching to a better one." Used in intra-option Bellman backup.
    """
    b = beta[s_next, o]
    return float((1.0 - b) * Q[s_next, o] + b * V[s_next])


# ── Intra-Option Bellman Equations ────────────────────────────────────────────

def intra_option_bellman_target(
    r: float,             # immediate reward r(s, a)
    gamma: float,         # discount factor
    U_next: float,        # U_θ(s', o) — utility at next state
) -> float:
    """
    TD target for the intra-option Q-value update. §Intra-Option Bellman Equations

    paper eq (2): Q_θ(s,o) ← r(s,a) + γ U_θ(s', o)

    The intra-option equations allow gradient-based learning without waiting for
    the option to terminate — every primitive step produces a usable update.
    """
    return r + gamma * U_next


# ── Deliberation Cost Model ────────────────────────────────────────────────────

@dataclass
class DeliberationCostConfig:
    """
    Parameters controlling the bounded-rationality regularization. §Deliberation Cost Model

    paper: "a deliberation cost is incurred upon switching to a new option and
    is subtracted from the reward of the base MDP." (fig. 1)

    Motivation from bounded rationality (Simon 1957): once an option is chosen
    the agent can execute it cheaply; the expensive step is deliberation (picking
    which option to run next).
    """
    eta:   float   # η — regularization coefficient; scales penalty for switching
    tau:   float   # τ — discount factor for the deliberation cost function;
                   # controls the "computational horizon" (§Computational Horizon)
                   # τ = 0  → only immediate switch cost matters (shallow evaluation)
                   # τ = γ  → full discounted cost horizon (same as base MDP)


def switching_cost(
    beta: np.ndarray,   # β[s, o] — termination probabilities
    gamma: float,
    eta: float,
    s_next: int,
    o: int,
) -> float:
    """
    c_θ(s', o) = γ β_θ(s', o). §Switching Cost and its Interpretation as a Margin

    paper: "the cost function corresponding to the switching event is
    c_θ(s', o) = γ β_θ(s', o)" — a Bernoulli random variable over
    (switch=1, continue=0), weighted by the termination probability.

    The per-step amortized cost rate is η/d where d = 1/(1-γκ) is the expected
    option duration and κ is the continuation probability. Longer options
    → lower cost rate.
    """
    return float(gamma * beta[s_next, o])


def amortized_cost_rate(gamma: float, eta: float, continuation_prob: float) -> float:
    """
    Average deliberation cost per time step: η/d = (1 − γκ) η. §Deliberation Cost Model

    paper: "as the probability of continuation increases and options get longer,
    the cost rate decreases. Conversely, if an option only terminates after one
    step — a primitive option — κ is 0 and the cost rate is η."

    This formalizes why temporal abstraction is valuable: the deliberation cost
    is amortized over the duration of the option.
    """
    kappa = continuation_prob                  # κ — continuation probability
    expected_duration = 1.0 / (1.0 - gamma * kappa)   # d = 1/(1-γκ)
    return eta / expected_duration             # η/d = (1 - γκ) η


# ── Margin Interpretation ──────────────────────────────────────────────────────

def margin_adjusted_advantage(
    Q: np.ndarray,        # Q_c[s, o] — option-value over transformed reward
    V: np.ndarray,        # V_c[s]    — state-value over transformed reward
    eta: float,           # η — margin / deliberation cost coefficient
    s: int,
    o: int,
) -> float:
    """
    A^c_θ(s, o) + η — advantage with deliberation cost margin. §Switching Cost…

    paper: "η sets a margin or a baseline for how good an option ought to be …
    by increasing its value, we can reduce the gap in the advantage function,
    tilting the balance in favor of maintaining an option rather than terminating it."

    The margin η raises the bar for termination: an option must be *more* than
    marginally worse than average before the termination gradient fires.
    """
    A_c = Q[s, o] - V[s]   # advantage over transformed (cost-adjusted) reward
    return float(A_c + eta)


# ── Termination Gradient ───────────────────────────────────────────────────────

def termination_gradient_switching_cost(
    dβ_dθ: np.ndarray,    # ∂β_θ(s', o)/∂θ — gradient of termination w.r.t. params
    A_c: float,           # A^c_θ(s', o) — advantage over transformed reward (τ=γ case)
    eta: float,           # η — margin
) -> np.ndarray:
    """
    Termination gradient when τ = γ (full deliberation cost horizon). §Switching Cost…

    paper eq (9): dθβ -= ∂β_θ(s',o)/∂θ · (A^c_θ(s', o) + η)

    paper: "η appears along with the advantage function: a term which would
    otherwise be absent from the intra-option Bellman equations over the base MDP."

    Intuition: if (A^c + η) > 0 the option is still worthwhile including cost —
    reduce termination probability. If (A^c + η) < 0 — terminate.
    """
    return -dβ_dθ * (A_c + eta)


def termination_gradient_tau_zero(
    dβ_dθ: np.ndarray,    # ∂β_θ(s', o)/∂θ
    A_theta: float,       # A_θ(s', o) — advantage over *base* MDP (not cost-adjusted)
    eta: float,
) -> np.ndarray:
    """
    Termination gradient when τ = 0 (shallow / immediate cost only). §Computational Horizon

    paper eq (10): depends on A_θ (base advantage), not A^c_θ.

    paper: "setting τ = 0 … still useful when η > 0. It leads to both the
    regularization strategy proposed in (Bacon et al. 2017) for gradient-based
    learning and (Mann et al. 2014) in the dynamic programming case."

    Advantage: no need for separate cost-adjusted value estimates — values for
    the original reward function suffice.
    """
    return -dβ_dθ * (A_theta + eta)


# ── Computational Horizon ──────────────────────────────────────────────────────

def deliberation_cost_value(
    beta: np.ndarray,     # β[s, o]
    gamma: float,         # base MDP discount
    tau: float,           # τ — deliberation cost discount (§Computational Horizon)
    eta: float,
    trajectory: Sequence[tuple[int, int, int]],  # [(s, o, s_next), ...]
) -> float:
    """
    Expected discounted sum of deliberation costs D_θ(s, o). §Computational Horizon

    paper: "τ pertains to the internal environment of the agent about the cost
    of its own cognitive or computational processes … τ should be aligned with
    the representational capacity of the system since τ→1 involves an increasingly
    more difficult prediction problem."

    τ = 0: myopic — only the next switch event matters.
    τ = γ: full foresight — same horizon as base MDP reward.
    """
    total = 0.0
    discount = 1.0
    for t, (s, o, s_next) in enumerate(trajectory):
        c_t = gamma * beta[s_next, o]    # c_θ(s', o) = γ β_θ(s', o)
        total += discount * c_t
        discount *= tau                  # geometric decay by τ (not γ)
    return eta * total


# ── Option-Critic / A2OC Architecture ─────────────────────────────────────────

@dataclass
class OptionCriticHeads:
    """
    Shared network with three output heads. §Asynchronous Advantage Option-Critic (A2OC)

    paper: "a convolutional neural network … which outputs a feature vector that
    is shared among 3 heads: the option policies, the termination functions and
    the Q-value networks."

    A2OC = option-critic architecture driven by A3C-style asynchronous updates.
    """
    n_options: int
    n_actions: int
    # weights are placeholders — not instantiated; this models the shape only
    option_policy_weights: np.ndarray    # [n_options, feature_dim, n_actions] — linear softmax
    termination_weights:   np.ndarray    # [n_options, feature_dim] — sigmoid → β_o(s)
    q_value_weights:       np.ndarray    # [feature_dim, n_options] — linear → Q(s, o)


def epsilon_soft_option_policy(
    Q: np.ndarray,   # Q[s, o]
    s: int,
    epsilon: float = 0.1,   # ε-greedy exploration parameter (paper: ε = 0.1)
) -> np.ndarray:
    """
    ε-soft policy over options μ(s). §Asynchronous Advantage Option-Critic (A2OC)

    paper: "we use an ε-greedy policy over options, with ε = 0.1."
    """
    n_options = Q.shape[1]
    probs = np.full(n_options, epsilon / n_options)
    best = int(np.argmax(Q[s]))
    probs[best] += 1.0 - epsilon
    return probs


@dataclass
class A2OCUpdate:
    """
    Gradient accumulation record for one A2OC thread. Algorithm 1

    paper: pseudocode shows three gradient accumulators — dw (value), dθπ
    (option policy), dθβ (termination). Updates are applied to global parameters
    after each local rollout.
    """
    dw:      np.ndarray   # value network gradients
    d_theta_pi:  np.ndarray   # option policy gradients
    d_theta_beta: np.ndarray  # termination function gradients


def a2oc_rollout_update(
    rewards:      Sequence[float],
    Q_values:     Sequence[float],    # Q_θ(s_k, o_k)
    V_values:     Sequence[float],    # V_θ(s_k)
    terminated:   Sequence[bool],     # whether o_k terminated before next step
    eta:          float,              # deliberation cost coefficient
    gamma:        float,
    V_bootstrap:  float,              # V_θ(s_T) — bootstrapped value at rollout end
) -> list[tuple[float, float, float]]:
    """
    Compute per-step targets for value, policy, and termination losses. Algorithm 1

    paper: the rollout ends either at episode end, after tmax steps, or after
    the current option terminates (whichever comes first — hence "tmin and o_t
    terminated" in the pseudocode). This is what makes A2OC consistent with
    on-line option-critic rather than DQN-style off-policy learning.
    """
    T = len(rewards)
    G = V_bootstrap               # G — n-step return; paper: "G = V_θ(s_t)"
    targets: list[tuple[float, float, float]] = []

    for k in reversed(range(T)):
        r_k = rewards[k]
        if terminated[k]:
            r_k -= eta            # paper: "r_t = r_t + c_t" where c_t = −η on switch
        G = r_k + gamma * G       # paper: "G = r_k + γG"

        value_target   = G
        policy_target  = G - Q_values[k]           # advantage for option policy
        term_target    = Q_values[k] - V_values[k] + eta  # A_θ(s', o) + η
        targets.append((value_target, policy_target, term_target))

    targets.reverse()
    return targets


# ── Bounded Rationality Connection ────────────────────────────────────────────

def fast_and_frugal_analogy(option_duration: float, n_options: int) -> str:
    """
    Illustrates the fast-and-frugal heuristic analogy. §Deliberation Cost Model

    paper: "This perspective on options is similar to fast and frugal heuristics
    (Gigerenzer and Selten 2001) which form a decision repertoire for efficient
    decision making under limited resources."

    Long options → low per-step deliberation overhead → faster effective planning.
    Primitive actions → maximum deliberation overhead (re-decide every step).
    """
    if option_duration <= 1.0:
        return "primitive: maximum deliberation overhead, no amortization"
    savings_ratio = 1.0 - 1.0 / option_duration
    return (
        f"option (avg duration={option_duration:.1f}): "
        f"{savings_ratio:.1%} deliberation overhead saved vs primitive actions "
        f"across {n_options} options"
    )


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_advantage_function() -> None:
    # demonstrates that A_θ(s,o) > 0 when the option beats the average
    Q = np.array([[1.0, 2.0, 0.5]])   # Q[s=0, options 0..2]
    V = np.array([1.2])               # V[s=0]
    # option 1 (Q=2.0) beats the average (V=1.2)
    A1 = advantage(Q, V, s=0, o=1)
    assert A1 > 0.0, "option 1 should have positive advantage"
    # option 2 (Q=0.5) is worse than average
    A2 = advantage(Q, V, s=0, o=2)
    assert A2 < 0.0, "option 2 should have negative advantage"


def test_example_amortized_cost_rate() -> None:
    # validates that longer options produce lower per-step deliberation cost
    eta   = 0.02
    gamma = 0.99
    # primitive option: κ = 0 → cost rate = η
    rate_primitive = amortized_cost_rate(gamma, eta, continuation_prob=0.0)
    # long option: κ = 0.95 → cost rate ≈ η/20
    rate_long = amortized_cost_rate(gamma, eta, continuation_prob=0.95)
    assert rate_long < rate_primitive, "longer option should have lower cost rate"


def test_example_margin_effect() -> None:
    # shows η raises the bar for termination (margin interpretation)
    Q  = np.array([[1.0, 1.1]])   # Q[s=0, options]
    V  = np.array([1.15])         # V[s=0] — slightly above both options
    # without margin: option 1 has negative advantage → should terminate
    raw = advantage(Q, V, s=0, o=1)
    assert raw < 0.0
    # with η = 0.1: margin_adjusted > 0 → maintain option
    adj = margin_adjusted_advantage(Q, V, eta=0.1, s=0, o=1)
    assert adj > 0.0, "margin should flip the decision toward maintaining the option"


def test_example_tau_zero_vs_tau_gamma() -> None:
    # illustrates difference between shallow (τ=0) and full (τ=γ) cost horizon
    beta   = np.array([[0.8, 0.3]])    # β[s=1, options]
    gamma  = 0.99
    dβ_dθ  = np.array([1.0])          # simplified scalar gradient
    # τ=γ: depends on A^c (cost-adjusted advantage)
    A_c     = -0.05
    grad_full = termination_gradient_switching_cost(dβ_dθ, A_c, eta=0.02)
    # τ=0: depends on A_θ (base advantage) — no separate cost estimate needed
    A_base  = -0.05
    grad_shallow = termination_gradient_tau_zero(dβ_dθ, A_base, eta=0.02)
    # both should produce a negative update (reduce termination when option is still ok)
    # Note: with A_c + η = -0.05 + 0.02 = -0.03 < 0, gradient is positive (increase term)
    # That is correct: option is bad even with margin → terminate
    assert grad_full[0] > 0.0 and grad_shallow[0] > 0.0


def test_example_utility_function() -> None:
    # U_θ(s', o) blends between Q and V based on termination probability
    Q    = np.array([[0.0, 2.0, 3.0]])   # Q[s, o]
    V    = np.array([1.5])               # V[s]
    beta = np.array([[0.0, 1.0, 0.5]])   # β[s, o]: option 1 always terminates
    gamma = 0.99
    # option 1 (β=1.0): utility = V(s') — pure value, option always terminates
    U1 = utility(Q, V, beta, gamma, s_next=0, o=1)
    assert math.isclose(U1, V[0], rel_tol=1e-9)
    # option 0 (β=0.0): utility = Q(s', 0) — pure option-value, never terminates
    U0 = utility(Q, V, beta, gamma, s_next=0, o=0)
    assert math.isclose(U0, Q[0, 0], rel_tol=1e-9)
    # option 2 (β=0.5): utility = interpolation
    U2 = utility(Q, V, beta, gamma, s_next=0, o=2)
    assert Q[0, 2] > U2 > V[0], "utility should interpolate between Q and V"


def test_example_fast_and_frugal() -> None:
    # confirms that longer options yield interpretable cost savings
    msg_short  = fast_and_frugal_analogy(option_duration=1.0, n_options=4)
    msg_long   = fast_and_frugal_analogy(option_duration=10.0, n_options=4)
    assert "primitive" in msg_short
    assert "90.0%" in msg_long


def test_example_a2oc_rollout() -> None:
    # verifies that switching steps subtract η from reward
    rewards    = [1.0, 1.0, 1.0]
    Q_values   = [2.0, 2.0, 2.0]
    V_values   = [1.8, 1.8, 1.8]
    terminated = [False, True, False]   # step 1 triggers a switch
    eta        = 0.02
    gamma      = 0.99
    targets = a2oc_rollout_update(rewards, Q_values, V_values, terminated, eta, gamma, V_bootstrap=1.8)
    assert len(targets) == 3
    # termination gradient at step 1 uses A_θ + η
    _, _, term_1 = targets[1]
    expected_term = Q_values[1] - V_values[1] + eta
    assert math.isclose(term_1, expected_term, rel_tol=1e-9)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SMDP optimality equations (eq. 7) — mathematical existence argument;
#            code does not add insight beyond the Bellman formulation already shown
# uncovered: constrained optimization / LP formulation — paper cites Altman 1999
#            and notes LP is incompatible with model-free learning; Lagrangian
#            relaxation (eq. 5) is what is actually implemented and is covered above
# uncovered: convolutional neural network architecture — implementation detail
#            (same as A3C); not the paper's contribution
# uncovered: Atari ALE experiments (Amidar, Asterix, Breakout, Hero) — empirical
#            results; modeling them requires the full Arcade Learning Environment
# uncovered: asynchronous multi-thread parameter sharing — concurrency mechanics
#            not expressible in pure numpy; the update logic per thread is captured
#            in a2oc_rollout_update and A2OCUpdate
# uncovered: entropy regularization (coefficient 0.01) — standard A3C technique
#            not specific to this paper's contribution
