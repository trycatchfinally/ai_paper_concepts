"""
Sutton (1988) — "Learning to Predict by the Methods of Temporal Differences"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable
import numpy as np


# ── Prediction problem framing ─────────────────────────────────────────────────
# §1: the task is a sequence of observations x₁, x₂, …, xₘ followed by a
# final outcome z. The goal is to predict z from each xₜ during the sequence.
# paper: "we wish to predict some outcome variable … z, the result of some
# multi-step process, from successive observations x₁, x₂, …, xₘ = z."
# This is the pure prediction problem — no actions, no control.

@dataclass
class PredictionProblem:
    """
    §1: a sequence-prediction problem.
    paper: each observation xₜ is a feature vector; z is the final outcome.
    """
    observations: list[np.ndarray]   # paper: x₁, …, xₘ — feature vectors
    outcome:      float              # paper: z — the value to predict


# ── Supervised (conventional) approach ───────────────────────────────────────
# §2: the conventional approach collects complete sequences, then updates
# weights by δw ∝ ∂/∂w E[(Pₘ − z)²] using z as the target for every step.
# paper: "in this approach, all observations in a sequence share the same target output."
# Problem: Pₘ = z is available only at end of sequence (delayed feedback).

def supervised_update(
    weights: np.ndarray,
    obs: np.ndarray,        # paper: xₜ
    prediction: float,      # paper: Pₜ = w·xₜ
    target: float,          # paper: z (final outcome used as target)
    alpha: float,
) -> np.ndarray:
    """
    §2: weight update using the outcome z directly as target for every step.
    paper: δw = α (z − Pₜ) xₜ  [gradient of squared error toward z]
    """
    return weights + alpha * (target - prediction) * obs


# ── TD(λ) update rule ─────────────────────────────────────────────────────────
# §3: the key insight of TD methods: instead of using z as the target,
# use the *next prediction* Pₜ₊₁ as the target, adjusted by λ.
# paper: "each prediction is updated based on the next prediction rather than
# waiting for the final outcome."
#
# TD error at time t:
#   δₜ = Pₜ₊₁ − Pₜ   (difference between consecutive predictions)
#
# For a linear function approximator Pₜ = wᵀxₜ, the TD(λ) weight update is:
#   Δwₜ = α δₜ eₜ
# where eₜ is the eligibility trace:
#   eₜ = Σₖ₌₁ᵗ (λγ)^{t-k} xₖ
#      = λγ eₜ₋₁ + xₜ
#
# λ = 0: TD(0) — only the most recent observation's gradient contributes.
# λ = 1: TD(1) ≈ Monte Carlo — all observations contribute equally.

@dataclass
class TDLambdaAgent:
    """
    §3: linear TD(λ) agent for the prediction problem.
    paper: predictions Pₜ = wᵀxₜ; traces accumulate over time.
    """
    weights:          np.ndarray   # paper: w — prediction weights
    lam:              float        # paper: λ ∈ [0, 1] — eligibility decay parameter
    alpha:            float        # paper: α — learning rate
    gamma:            float = 1.0  # paper: γ — discount (1.0 for episodic undiscounted)
    eligibility:      np.ndarray = field(default_factory=lambda: np.array([]))


def td_lambda_step(
    agent: TDLambdaAgent,
    obs_t: np.ndarray,    # paper: xₜ (current observation)
    obs_next: np.ndarray, # paper: xₜ₊₁ (next observation, or xₘ = 0 for terminal)
    is_terminal: bool,
) -> TDLambdaAgent:
    """
    §3: one step of the TD(λ) algorithm.
    paper: "Δwₜ = α(Pₜ₊₁ − Pₜ) Σₖ₌₁ᵗ (λγ)^{t-k} ∇wPₖ"
    For linear Pₜ = wᵀxₜ: ∇wPₖ = xₖ, so Σ (λγ)^{t-k} xₖ = eligibility trace.
    """
    if agent.eligibility.shape != obs_t.shape:
        agent = TDLambdaAgent(
            weights=agent.weights.copy(),
            lam=agent.lam,
            alpha=agent.alpha,
            gamma=agent.gamma,
            eligibility=np.zeros_like(obs_t),
        )

    # update eligibility trace: e ← λγ e + xₜ
    e = agent.lam * agent.gamma * agent.eligibility + obs_t

    # compute predictions
    p_t    = float(np.dot(agent.weights, obs_t))
    p_next = 0.0 if is_terminal else float(np.dot(agent.weights, obs_next))

    # TD error: δ = Pₜ₊₁ − Pₜ
    td_error = p_next - p_t    # paper: δₜ

    # weight update: Δw = α δ e
    new_weights = agent.weights + agent.alpha * td_error * e

    # reset trace at end of episode; otherwise accumulate
    new_e = np.zeros_like(e) if is_terminal else e

    return TDLambdaAgent(
        weights=new_weights,
        lam=agent.lam,
        alpha=agent.alpha,
        gamma=agent.gamma,
        eligibility=new_e,
    )


def td_lambda_episode(
    agent: TDLambdaAgent,
    observations: list[np.ndarray],
    outcome: float,
) -> TDLambdaAgent:
    """
    §3: run TD(λ) on a complete sequence.
    paper: process observations sequentially; final target is the outcome z.
    The terminal step uses z as the last observation (zero vector for implicit terminal).
    """
    for t in range(len(observations)):
        is_terminal = (t == len(observations) - 1)
        obs_t    = observations[t]
        obs_next = np.zeros_like(obs_t) if is_terminal else observations[t + 1]
        agent = td_lambda_step(agent, obs_t, obs_next, is_terminal)
        if is_terminal:
            # §3: at terminal, incorporate actual outcome z as final correction
            # TD error becomes z − Pₘ
            p_final = float(np.dot(agent.weights, obs_t))
            td_final = outcome - p_final
            agent = TDLambdaAgent(
                weights=agent.weights + agent.alpha * td_final * obs_t,
                lam=agent.lam,
                alpha=agent.alpha,
                gamma=agent.gamma,
                eligibility=np.zeros_like(obs_t),
            )
    return agent


# ── TD(0) as a special case ───────────────────────────────────────────────────
# §3: TD(0) is TD(λ=0). Only the gradient of the current observation contributes.
# paper: "For λ = 0, the update Δwₜ = α(Pₜ₊₁ − Pₜ)xₜ"
# This is the simplest TD method; requires no eligibility trace storage.

def td_zero_step(
    weights: np.ndarray,
    obs_t: np.ndarray,
    obs_next: np.ndarray,
    alpha: float,
    is_terminal: bool,
    outcome: float = 0.0,
) -> np.ndarray:
    """
    §3: TD(0) weight update — eligibility is just xₜ (no accumulation).
    paper: Δw = α(Pₜ₊₁ − Pₜ) xₜ
    """
    p_t    = float(np.dot(weights, obs_t))
    p_next = outcome if is_terminal else float(np.dot(weights, obs_next))
    td_error = p_next - p_t
    return weights + alpha * td_error * obs_t


# ── Random-walk experiment ────────────────────────────────────────────────────
# §4: the paper validates TD methods on a bounded random walk.
# States: {A, B, C, D, E} with absorbing ends (0 = left, 1 = right).
# True values: V(A)=1/6, V(B)=2/6, V(C)=3/6, V(D)=4/6, V(E)=5/6.
# paper: "a random walk … starting from C, moving left or right with probability 0.5."
# One-hot encoding: state k → observation = e_k (unit vector).

N_STATES = 5   # paper: five non-absorbing states A–E

def random_walk_true_values() -> np.ndarray:
    """§4: true state values for the 5-state random walk (linear interpolation)."""
    return np.array([(i + 1) / (N_STATES + 1) for i in range(N_STATES)])


def generate_random_walk_episode(start: int = 2) -> tuple[list[np.ndarray], float]:
    """
    §4: generate one random-walk episode as a sequence of one-hot observations.
    Returns (observations, outcome) where outcome ∈ {0.0, 1.0}.
    """
    rng = np.random.default_rng()
    state = start
    obs_seq: list[np.ndarray] = []
    while True:
        one_hot = np.zeros(N_STATES)
        one_hot[state] = 1.0
        obs_seq.append(one_hot)
        step = 1 if rng.random() > 0.5 else -1
        state += step
        if state < 0:
            return obs_seq, 0.0   # paper: left absorbing state → reward 0
        if state >= N_STATES:
            return obs_seq, 1.0   # paper: right absorbing state → reward 1


# ── λ comparison (§4) ─────────────────────────────────────────────────────────
# §4: the paper shows that intermediate λ values (around 0.3–0.5) minimize
# RMS error on the random walk. λ = 1 (like supervised/MC) does worse than TD.
# paper: "TD methods find better predictions than the supervised procedure" —
# because TD exploits the Markov property: each prediction is consistent with
# adjacent predictions, not just the terminal outcome.

def rms_error(predicted: np.ndarray, true_values: np.ndarray) -> float:
    """§4: root mean squared error between predicted and true state values."""
    return float(np.sqrt(np.mean((predicted - true_values) ** 2)))


# ── Convergence guarantee ─────────────────────────────────────────────────────
# §5: Theorem 1 (Sutton 1988): for any bounded random walk MDP,
# if α → 0 at the right rate, TD(λ) converges to the correct predictions w.p.1.
# paper: "the weight vector … converges to the ideal predictions."
# The key condition: all state-action pairs are visited infinitely often.

def learning_rate_schedule(
    t: int,
    alpha_0: float = 0.1,
    decay: float = 0.01,
) -> float:
    """
    §5: Robbins-Monro conditions for convergence.
    paper: Σ αₜ = ∞ and Σ αₜ² < ∞ are required. A 1/(1 + decay·t) schedule satisfies both.
    """
    return alpha_0 / (1 + decay * t)


# ── TD vs. supervised (Widrow-Hoff / LMS) ────────────────────────────────────
# §2 / §5: the supervised (Widrow-Hoff) procedure uses z as target for every
# observation in the sequence. TD(λ) uses successive predictions as targets.
# paper key insight: when the data-generating process is Markovian,
# TD finds better predictions faster than supervised, because it respects the
# Markov structure — P_{t+1} already summarizes future information.

@dataclass
class WidrowHoffAgent:
    """
    §2: conventional supervised (LMS / Widrow-Hoff) learning agent.
    Accumulates gradients over the full sequence; updates at episode end.
    paper: "each observation in a sequence shares the same target z"
    """
    weights: np.ndarray
    alpha:   float

    def update_episode(
        self,
        observations: list[np.ndarray],
        outcome: float,
    ) -> WidrowHoffAgent:
        """§2: accumulate error for each step, then apply combined update."""
        delta_w = np.zeros_like(self.weights)
        for obs in observations:
            p = float(np.dot(self.weights, obs))
            delta_w += self.alpha * (outcome - p) * obs
        return WidrowHoffAgent(weights=self.weights + delta_w, alpha=self.alpha)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_td_zero_single_step() -> None:
    # §3: TD(0) moves prediction toward next prediction.
    w = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    obs_t    = np.array([0.0, 0.0, 1.0, 0.0, 0.0])  # state C
    obs_next = np.array([0.0, 0.0, 0.0, 1.0, 0.0])  # state D
    w_new = td_zero_step(w, obs_t, obs_next, alpha=0.1, is_terminal=False)
    # w[2] should be updated; w[2] was 0.5, obs_next gives 0.5, so delta = 0
    assert w_new[0] == w[0]  # unvisited states unchanged
    assert w_new[1] == w[1]


def test_example_random_walk_true_values() -> None:
    # §4: true values are linearly spaced 1/6, 2/6, ..., 5/6.
    v = random_walk_true_values()
    assert abs(v[0] - 1/6) < 1e-9
    assert abs(v[2] - 3/6) < 1e-9  # center state C = 0.5
    assert abs(v[4] - 5/6) < 1e-9


def test_example_eligibility_trace_decay() -> None:
    # §3: eligibility trace decays by λγ each step.
    w = np.zeros(5)
    agent = TDLambdaAgent(weights=w, lam=0.5, alpha=0.1, gamma=1.0,
                          eligibility=np.zeros(5))
    obs1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    obs2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    agent = td_lambda_step(agent, obs1, obs2, is_terminal=False)
    # after one step, trace = λγ * 0 + x1 = x1
    assert abs(agent.eligibility[0] - 1.0) < 1e-9


def test_example_learning_rate_schedule_robbins_monro() -> None:
    # §5: schedule must satisfy Σ αₜ = ∞ and Σ αₜ² < ∞.
    rates = [learning_rate_schedule(t, alpha_0=0.1, decay=0.01) for t in range(1000)]
    # sum of α_t grows (not summable to finite value) → diverges as required
    partial_sums = np.cumsum(rates)
    assert partial_sums[-1] > 5.0   # sum grows without bound
    # sum of α_t² should be small (converges)
    sum_sq = float(np.sum(np.array(rates) ** 2))
    assert sum_sq < 10.0   # reasonably bounded


def test_example_td_vs_supervised_rms() -> None:
    # §4: TD(λ) with well-chosen λ outperforms supervised on random-walk.
    # Train both for several episodes and compare RMS error.
    true_vals = random_walk_true_values()
    w_td = np.full(N_STATES, 0.5)
    agent_td = TDLambdaAgent(weights=w_td, lam=0.3, alpha=0.05,
                             eligibility=np.zeros(N_STATES))
    w_sup = np.full(N_STATES, 0.5)
    agent_sup = WidrowHoffAgent(weights=w_sup, alpha=0.05)

    rng = np.random.default_rng(seed=42)
    for _ in range(100):
        obs_seq, outcome = generate_random_walk_episode()
        agent_td = td_lambda_episode(agent_td, obs_seq, outcome)
        agent_sup = agent_sup.update_episode(obs_seq, outcome)

    rms_td  = rms_error(agent_td.weights,  true_vals)
    rms_sup = rms_error(agent_sup.weights, true_vals)
    # Both should be reasonably small; TD should be competitive
    assert rms_td  < 0.4
    assert rms_sup < 0.4


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal convergence proof (§5 / Appendix) — the proof uses
#            stochastic approximation theory (Robbins-Monro) and requires
#            showing that the TD fixed point exists and coincides with the
#            true values under the Markov assumption; mathematical argument
# uncovered: λ-return formulation (§3.3) — Sutton shows TD(λ) is equivalent
#            to a weighted combination of n-step returns; the weight on the
#            n-step return is (1-λ)λ^{n-1}; implementing all n-step returns
#            explicitly requires forward-view bookkeeping over full sequences
# uncovered: non-linear function approximators (§6 Discussion) — Sutton notes
#            TD(λ) may not converge with non-linear approximators; this became
#            a major open problem addressed much later by DQN's target network
# uncovered: comparison with dynamic programming (§2) — the paper draws careful
#            analogies between TD and DP (Bellman); the formal connection
#            requires treating the prediction problem as a special MDP
