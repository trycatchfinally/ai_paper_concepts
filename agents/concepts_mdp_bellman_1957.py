"""
Bellman (1957) — "A Markovian Decision Process"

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


# ── State and action spaces ───────────────────────────────────────────────────
# Paper §1: discrete-state Markov process where decisions are made at each stage.
# A "Markovian decision process" (MDP) adds a choice of action at each state.
# The "decision" maps a state to an action (policy).

State  = int  # paper: state i in {1, …, N}
Action = int  # paper: decision k; each action yields different transition probabilities

# ── Transition model ──────────────────────────────────────────────────────────
# Paper §1: p_{ij}(k) = probability of going from state i to state j under decision k
# Organized here as a 3-D array: transitions[action, from_state, to_state]

@dataclass
class MDPModel:
    n_states:  int                       # paper: N
    n_actions: int
    # transitions[a, s, s'] = p_{ss'}(a); paper: p_{ij}(k)
    transitions: np.ndarray              # shape (n_actions, n_states, n_states)
    # rewards[a, s] = expected immediate reward r(s, a); paper: q_i(k)
    rewards: np.ndarray                  # shape (n_actions, n_states)
    discount: float = 0.9               # paper: discount factor β (called α in later literature)


# ── Policy ────────────────────────────────────────────────────────────────────
# Paper §2: a "policy" (or "strategy") maps each state to a decision.
# A stationary deterministic policy: π: State → Action

Policy = Callable[[State], Action]


def greedy_policy(q_values: np.ndarray) -> np.ndarray:
    """
    Return the greedy action for each state given Q values.
    Paper §4: the optimal policy selects the action maximizing value.
    q_values shape: (n_states, n_actions)
    """
    result: np.ndarray[Any, np.dtype[Any]] = np.argmax(q_values, axis=1)   # paper: argmax_k [q_i(k) + β Σ_j p_{ij}(k) V(j)]
    return result


# ── Value function ────────────────────────────────────────────────────────────
# Paper §2: V(i) = "total expected return" (discounted sum of future rewards)
# starting in state i and following the optimal policy.
# V satisfies the Bellman optimality equation (§2, Theorem I):
#
#   V(i) = max_k { q_i(k) + β * Σ_j p_{ij}(k) * V(j) }
#
# This is the core result of the paper.

def bellman_backup(model: MDPModel, v: np.ndarray) -> np.ndarray:
    """
    One application of the Bellman optimality operator T (§2).
    Returns the updated value vector TV where (TV)(i) = max_k {r(i,k) + β Σ_j p(k,i,j) V(j)}.
    """
    n = model.n_states
    q = np.zeros((n, model.n_actions))
    for a in range(model.n_actions):
        # paper: q_i(k) + β * Σ_j p_{ij}(k) * V(j)
        q[:, a] = model.rewards[a] + model.discount * model.transitions[a] @ v
    result: np.ndarray[Any, np.dtype[Any]] = q.max(axis=1)  # paper: max_k over decisions
    return result


# ── Value iteration ───────────────────────────────────────────────────────────
# Paper §4 (proof of Theorem I): repeatedly apply Bellman operator until convergence.
# Convergence is guaranteed because T is a contraction with factor β < 1 (§4 proof).
# This algorithm is called "successive approximations" or "value iteration."

def value_iteration(
    model: MDPModel,
    tol: float = 1e-8,
    max_iter: int = 10_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve MDP via value iteration (§4 method of successive approximations).
    Returns (V*, π*): optimal value vector and optimal policy array.
    """
    v = np.zeros(model.n_states)  # paper: start with any bounded function V_0
    for _ in range(max_iter):
        v_new = bellman_backup(model, v)
        if np.max(np.abs(v_new - v)) < tol:          # paper: convergence in sup-norm
            v = v_new
            break
        v = v_new
    # extract greedy policy from converged values
    q = np.zeros((model.n_states, model.n_actions))
    for a in range(model.n_actions):
        q[:, a] = model.rewards[a] + model.discount * model.transitions[a] @ v
    policy = greedy_policy(q)
    return v, policy


# ── Policy evaluation ─────────────────────────────────────────────────────────
# Paper §3: Theorem II — for a fixed policy π, the value function V^π satisfies
# a system of linear equations:
#   V^π(i) = q_i(π(i)) + β * Σ_j p_{ij}(π(i)) * V^π(j)
# Solving this system gives the exact value of the policy.

def policy_evaluation(model: MDPModel, policy: np.ndarray) -> np.ndarray:
    """
    Solve for V^π by inverting the Bellman policy-evaluation equations (§3 Theorem II).
    (I - β P^π) V^π = r^π  →  V^π = (I - β P^π)^{-1} r^π
    """
    n = model.n_states
    # gather transition matrix and reward vector for the given policy
    p_pi = model.transitions[policy, np.arange(n)]    # shape (n, n)
    r_pi = model.rewards[policy, np.arange(n)]        # shape (n,)
    # solve linear system; paper: Theorem II establishes unique solution exists
    a_mat = np.eye(n) - model.discount * p_pi         # (I - β P^π)
    v_pi: np.ndarray = np.linalg.solve(a_mat, r_pi)
    return v_pi


# ── Policy iteration ──────────────────────────────────────────────────────────
# §5 (Discussion): alternating policy evaluation and greedy improvement also
# converges to V* (Howard 1960 popularized the name; Bellman's paper establishes
# the theoretical groundwork via successive approximations).

def policy_iteration(model: MDPModel) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve MDP via policy iteration: evaluate, improve, repeat.
    Terminates when policy is stable — guaranteed in finite state/action spaces.
    """
    n = model.n_states
    policy = np.zeros(n, dtype=int)  # arbitrary starting policy
    for _ in range(1000):
        v = policy_evaluation(model, policy)
        # greedy improvement
        q = np.zeros((n, model.n_actions))
        for a in range(model.n_actions):
            q[:, a] = model.rewards[a] + model.discount * model.transitions[a] @ v
        new_policy = greedy_policy(q)
        if np.all(new_policy == policy):
            break
        policy = new_policy
    return v, policy


# ── Markoff matrix (stochastic matrix) ────────────────────────────────────────
# Paper §3 "Preliminaries on Markoff Matrices": a Markoff matrix M has non-negative
# entries and rows summing to 1. The paper proves that (I - βM) is invertible for
# 0 ≤ β < 1 and that the inverse has non-negative entries (needed for §4 proof).

def is_stochastic_matrix(m: np.ndarray, tol: float = 1e-9) -> bool:
    """Check that m is a Markoff matrix (§3 definition): non-negative, rows sum to 1."""
    return bool(
        np.all(m >= 0)
        and np.allclose(m.sum(axis=1), 1.0, atol=tol)
    )


# ── Finite-horizon generalization ─────────────────────────────────────────────
# Paper §7 (A Dynamic Programming Process): the N-stage problem
# V_N(i) = max_k { q_i(k) + β * Σ_j p_{ij}(k) * V_{N-1}(j) }
# starting from V_0(i) = 0. As N → ∞, V_N → V* (§4 Theorem I).

def finite_horizon_dp(model: MDPModel, horizon: int) -> np.ndarray:
    """
    Compute finite-horizon value function via backward induction (§7).
    Returns V_horizon: value starting from each state with 'horizon' stages remaining.
    """
    v = np.zeros(model.n_states)         # V_0 = 0 (paper: terminal condition)
    for _ in range(horizon):
        v = bellman_backup(model, v)      # V_{t+1} = T V_t
    return v


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_two_state_mdp() -> None:
    # Two states, two actions — minimal case illustrating the Bellman equation.
    # State 0 = "good", state 1 = "bad"; actions steer transition probabilities.
    transitions = np.array([
        [[0.9, 0.1], [0.4, 0.6]],  # action 0: stay mostly in same state
        [[0.5, 0.5], [0.1, 0.9]],  # action 1: more mixing
    ], dtype=float)
    rewards = np.array([
        [1.0, -1.0],   # action 0 rewards per state
        [0.5, -0.5],   # action 1 rewards per state
    ], dtype=float)
    model = MDPModel(n_states=2, n_actions=2,
                     transitions=transitions, rewards=rewards, discount=0.9)
    v_star, pi_star = value_iteration(model)
    _ = v_star, pi_star


def test_example_policy_evaluation_matches_vi() -> None:
    # Verify that policy evaluation of the VI-optimal policy recovers V*.
    transitions = np.array([
        [[0.8, 0.2], [0.3, 0.7]],
        [[0.6, 0.4], [0.5, 0.5]],
    ], dtype=float)
    rewards = np.array([[2.0, -1.0], [0.0, 1.0]], dtype=float)
    model = MDPModel(n_states=2, n_actions=2,
                     transitions=transitions, rewards=rewards, discount=0.95)
    v_vi, pi_vi = value_iteration(model)
    v_eval = policy_evaluation(model, pi_vi)
    # should be approximately equal; VI uses sup-norm convergence
    assert np.allclose(v_vi, v_eval, atol=1e-5)


def test_example_stochastic_matrix_check() -> None:
    # Verify the Markoff matrix property from §3 on a sample transition matrix.
    m = np.array([[0.7, 0.3], [0.2, 0.8]], dtype=float)
    assert is_stochastic_matrix(m)


def test_example_finite_vs_infinite_horizon() -> None:
    # §7: finite-horizon DP converges to V* as horizon grows.
    transitions = np.array([[[0.9, 0.1], [0.4, 0.6]],
                             [[0.5, 0.5], [0.1, 0.9]]], dtype=float)
    rewards = np.array([[1.0, -1.0], [0.5, -0.5]], dtype=float)
    model = MDPModel(n_states=2, n_actions=2,
                     transitions=transitions, rewards=rewards, discount=0.9)
    v_star, _ = value_iteration(model)
    v_finite = finite_horizon_dp(model, horizon=500)
    assert np.allclose(v_star, v_finite, atol=1e-4)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: continuous-state / continuous-time MDP extension (§6 Discussion) —
#            requires measure theory and functional analysis beyond a clean Python sketch
# uncovered: Theorem I proof detail (§4) — the argument that T is a contraction uses
#            Markoff matrix properties; better grasped from the math than from code
# uncovered: adaptive / learning control interpretation — Bellman's §6 discusses future
#            directions; actual RL algorithms (TD, Q-learning) came later (Sutton 1988,
#            Watkins 1992)
# uncovered: computational complexity analysis — paper proves existence, not complexity;
#            PSPACE-hardness of MDPs is a later result
