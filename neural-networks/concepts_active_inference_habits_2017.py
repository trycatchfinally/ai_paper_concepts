"""
Friston et al. (2016/2017) — "Active inference and learning"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import Sequence
import numpy as np

# ── Generative Model for Partially Observable MDPs ───────────────────────────

def likelihood_matrix(n_outcomes: int, n_states: int) -> np.ndarray:
    # Paper §2.1 Eq.(1.a): A — likelihood matrix Cat(A).
    # A[i,j] = Pr(outcome=i | hidden_state=j).
    # Observations depend only on the current state.
    A = np.ones((n_outcomes, n_states)) / n_outcomes
    return A


def transition_matrix(n_states: int) -> np.ndarray:
    # Paper §2.1 Eq.(1.b): B(π) — state transition matrix under policy π.
    # B[s′, s] = Pr(next_state=s′ | current_state=s, policy=π).
    B = np.eye(n_states)  # identity = no-op policy for illustration
    return B


def prior_preference(n_outcomes: int, preferred_outcome: int) -> np.ndarray:
    # Paper §2.1 Eq.(1.c): C — log prior preferences over outcomes.
    # U(o) = ln P(o) encodes what the agent "wants" to observe.
    C = np.zeros(n_outcomes)
    C[preferred_outcome] = 1.0    # log probability proportional to preference
    C = C - np.log(np.sum(np.exp(C)))  # normalise to valid log-probs
    return C  # type: ignore[no-any-return]


def test_prior_preference_favours_preferred_outcome() -> None:
    C = prior_preference(4, preferred_outcome=2)
    # Preferred outcome gets the highest log-probability (least negative)
    assert C[2] == max(C)


# ── Variational Free Energy (Discrete MDP) ───────────────────────────────────

def variational_free_energy_discrete(
    q_s: np.ndarray,          # approximate posterior over hidden states q(s)
    A: np.ndarray,            # likelihood matrix
    p_s: np.ndarray,          # prior over hidden states p(s)
    observation_idx: int,
) -> float:
    # Paper §2.3 Eq.(4): F = D[q(s) || p(s|o)] + ...
    # Simplified discrete form: F ≈ -<ln p(o|s)>_q + KL[q||p_prior]
    # Minimising F makes q(s) approximate the true posterior p(s|o).
    log_likelihood = float(np.dot(q_s, np.log(A[observation_idx, :] + 1e-12)))
    kl = float(np.sum(q_s * (np.log(q_s + 1e-12) - np.log(p_s + 1e-12))))
    return -log_likelihood + kl


def test_free_energy_decreases_with_better_posterior() -> None:
    A = np.array([[0.9, 0.1], [0.1, 0.9]])
    p_s = np.array([0.5, 0.5])
    obs = 0  # observed outcome 0
    # Good posterior: belief in state 0 high
    q_good = np.array([0.9, 0.1])
    # Bad posterior: uniform
    q_bad = np.array([0.5, 0.5])
    F_good = variational_free_energy_discrete(q_good, A, p_s, obs)
    F_bad = variational_free_energy_discrete(q_bad, A, p_s, obs)
    assert F_good < F_bad


# ── Expected Free Energy (Policy Selection) ──────────────────────────────────

def epistemic_value(
    q_s_next: np.ndarray,     # predicted hidden state distribution q(s_{t+1}|π)
    A: np.ndarray,            # likelihood matrix p(o|s)
) -> float:
    # Paper §2.3 Eq.(5,6): epistemic value = mutual information I(s; o) under policy π.
    # = expected reduction in uncertainty about states afforded by observations.
    # Drives explorative, information-seeking behaviour.
    # I(s;o) = H[E_s[p(o|s)]] - E_s[H[p(o|s)]]
    marginal_o = A @ q_s_next            # expected outcome distribution
    H_marginal = float(-np.sum(marginal_o * np.log(marginal_o + 1e-12)))
    H_conditional_avg = float(np.sum(q_s_next * (-np.sum(A * np.log(A + 1e-12), axis=0))))
    return H_marginal - H_conditional_avg


def extrinsic_value(
    q_o_next: np.ndarray,   # predicted outcome distribution
    C: np.ndarray,          # log prior preferences
) -> float:
    # Paper §2.3 Eq.(5): extrinsic value = expected utility E_q[U(o)] = E_q[ln P(o)].
    # Drives exploitative, goal-seeking behaviour toward preferred outcomes.
    return float(np.dot(q_o_next, C))


def expected_free_energy(
    q_s_next: np.ndarray,
    A: np.ndarray,
    C: np.ndarray,
) -> float:
    # Paper §2.3 Eq.(5,6): G(π) = −epistemic_value − extrinsic_value + ambiguity
    # (simplified: ignoring the ambiguity term for clarity).
    q_o_next = A @ q_s_next
    return -epistemic_value(q_s_next, A) - extrinsic_value(q_o_next, C)


def test_expected_free_energy_lower_for_informative_policy() -> None:
    # Paper §2.3: epistemic value = I(s; o) is maximised when state uncertainty is
    # high AND observations are diagnostic.  A policy leading to q_s = [0.5, 0.5]
    # under a diagnostic A yields more mutual information than one leading to
    # q_s = [0.9, 0.1] (agent already certain → observing teaches little).
    A = np.array([[0.9, 0.1], [0.1, 0.9]])  # highly diagnostic observations
    C = np.array([0.0, 0.0])               # no preference
    q_uncertain = np.array([0.5, 0.5])     # uncertain state → high epistemic value
    q_certain   = np.array([0.99, 0.01])   # already certain → low epistemic value
    G_uncertain = expected_free_energy(q_uncertain, A, C)
    G_certain   = expected_free_energy(q_certain,   A, C)
    # G = -(epistemic + extrinsic); higher epistemic value → more negative G
    assert G_uncertain < G_certain


# ── Policy Selection via Softmax ─────────────────────────────────────────────

def policy_posterior(
    G_values: Sequence[float],
    E_prior: Sequence[float],
    beta: float = 1.0,
) -> np.ndarray:
    # Paper §2.1 Eq.(1.e): π ~ softmax(E − β·G)
    # Policies with low expected free energy G and high prior E are preferred.
    # β (inverse precision/temperature) modulates the sharpness of selection.
    G = np.array(G_values)
    E = np.array(E_prior)
    logits = E - beta * G
    logits -= np.max(logits)  # numerical stability
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits)  # type: ignore[no-any-return]


def test_policy_posterior_sums_to_one() -> None:
    probs = policy_posterior(G_values=[1.0, 0.5, 2.0], E_prior=[0.0, 0.0, 0.0])
    assert abs(float(np.sum(probs)) - 1.0) < 1e-9


def test_low_G_policy_preferred() -> None:
    probs = policy_posterior(G_values=[2.0, 0.1], E_prior=[0.0, 0.0])
    # Policy 1 (G=0.1) should have higher probability than policy 0 (G=2.0)
    assert probs[1] > probs[0]


# ── Belief Updating (State Estimation) ───────────────────────────────────────

def state_estimation_update(
    q_s: np.ndarray,       # current approximate posterior q(s_t)
    A: np.ndarray,         # likelihood
    observation_idx: int,  # current observation o_t
    B_avg: np.ndarray,     # Bayesian model average of transition matrices
    prior_s: np.ndarray,   # predicted prior from previous time step
    step_size: float = 0.1,
) -> np.ndarray:
    # Paper §2.4 Eq.(7): gradient descent on F wrt state expectations.
    # State estimation combines likelihood of current observation with prior from
    # temporal predictions (forwards + backwards message passing / Bayesian smoother).
    log_likelihood = np.log(A[observation_idx, :] + 1e-12)
    log_prior      = np.log(prior_s + 1e-12)
    log_q          = log_likelihood + log_prior
    log_q          = log_q - np.max(log_q)       # numerical stability
    q_new          = np.exp(log_q)
    q_new          = q_new / np.sum(q_new)
    # Gradient descent step: blend old q toward new q
    q_updated = q_s + step_size * (q_new - q_s)
    q_updated = np.abs(q_updated)
    q_updated = q_updated / np.sum(q_updated)
    return q_updated  # type: ignore[no-any-return]


def test_state_estimation_concentrates_on_likely_state() -> None:
    A = np.array([[0.9, 0.1], [0.1, 0.9]])  # clear mapping
    q_s = np.array([0.5, 0.5])
    prior = np.array([0.5, 0.5])
    B_avg = np.eye(2)
    # Observe outcome 0 → should increase belief in state 0
    for _ in range(20):
        q_s = state_estimation_update(q_s, A, 0, B_avg, prior)
    assert q_s[0] > q_s[1]


# ── Habit Formation (Belief-Free Policy) ─────────────────────────────────────

def habit_policy_update(
    habit: np.ndarray,    # E — prior belief about which policy is habitual
    policy_posterior_probs: np.ndarray,  # posterior policy distribution π
    learning_rate: float = 0.01,
) -> np.ndarray:
    # Paper §2.4 / §5.2: habits emerge by accumulating evidence for which policies
    # are consistently selected.  The habit vector E updates as a running count of
    # policy posterior probability — an autodidactic process.
    updated = habit + learning_rate * (policy_posterior_probs - habit)
    return updated / np.sum(updated)  # type: ignore[no-any-return]


def test_repeated_policy_selection_builds_habit() -> None:
    n_policies = 3
    habit = np.ones(n_policies) / n_policies
    # Policy 1 is always selected
    posterior = np.array([0.05, 0.90, 0.05])
    for _ in range(100):
        habit = habit_policy_update(habit, posterior, learning_rate=0.05)
    assert habit[1] == max(habit)


# ── Dopamine as Precision / Reward Prediction Error ──────────────────────────

def precision_update(
    beta: float,        # current temperature (1/precision)
    G_posterior: float, # expected free energy under posterior policy beliefs
    G_prior: float,     # expected free energy under prior policy beliefs
) -> float:
    # Paper §2.4: temperature β (inverse precision) increases with expected free energy.
    # Reduction in expected G relative to prior → precision increase → dopamine
    # analogue.  Connects to Schultz-style reward prediction errors (§2.4).
    delta_G = G_prior - G_posterior   # positive when posterior improves on prior
    return max(0.01, beta - 0.1 * delta_G)


def test_precision_increases_when_expected_fe_decreases() -> None:
    beta_new = precision_update(beta=1.0, G_posterior=0.2, G_prior=1.0)
    assert beta_new < 1.0   # lower beta = higher precision = dopamine surge


# ── Active Inference Reduces to Bellman when Unambiguous ─────────────────────

def bellman_q_value(
    reward: float,
    gamma: float,
    v_next: float,
) -> float:
    # Paper §3 Eq.(8): under unambiguous states (o=s), active inference collapses
    # to classical Bellman dynamic programming.
    # Q(s, a) = r(s, a) + γ V(s')
    return reward + gamma * v_next


def bellman_optimal_policy(
    q_values: Sequence[float],
) -> int:
    # Paper §3: the optimal Bellman policy selects the action maximising Q.
    # Same as minimising expected free energy when there is no ambiguity.
    return int(np.argmax(q_values))


def test_bellman_selects_highest_q_action() -> None:
    q = [1.0, 5.0, 2.0]
    assert bellman_optimal_policy(q) == 1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: radial-maze foraging simulation (§4) — requires multi-step POMDP
#   environment with spatial layout and multi-trial learning
# uncovered: context & reversal learning simulation (§5.1) — needs parametric
#   Dirichlet prior updating over many trials
# uncovered: devaluation simulation (§5.2) — requires outcome-value manipulation
#   across a full habit-learning trajectory
# uncovered: Bayesian model averaging over policies for action selection —
#   needs the full policy set and associated transition tensors
