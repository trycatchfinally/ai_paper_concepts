"""
Rabiner (1989) — "A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from dataclasses import dataclass, field
from typing import NamedTuple


# ── HMM parameters ────────────────────────────────────────────────────────────
# Paper §II.B (elements of an HMM):
#   N: number of hidden states  S = {S₁,...,Sₙ}
#   M: number of observation symbols  V = {v₁,...,v_M}
#   A = {aᵢⱼ}: N×N state transition matrix  (paper eq. 7)
#   B = {bⱼ(k)}: N×M emission probability matrix  (paper eq. 8)
#   π = {πᵢ}: N initial state distribution  (paper eq. 9)
# λ = (A, B, π) is the compact notation for the full model (paper §II.B).

@dataclass
class HMM:
    """
    Discrete-symbol hidden Markov model (paper §II.B).
    All probability arrays are row-stochastic where applicable.
    """
    A:  np.ndarray   # N×N transition matrix; A[i,j] = P(q_{t+1}=Sⱼ | q_t=Sᵢ), eq. 7
    B:  np.ndarray   # N×M emission matrix;   B[j,k] = P(v_k at t | q_t=Sⱼ), eq. 8
    pi: np.ndarray   # N initial distribution; π[i] = P(q₁=Sᵢ), eq. 9

    @property
    def N(self) -> int:
        """Number of hidden states."""
        return int(self.A.shape[0])

    @property
    def M_symbols(self) -> int:
        """Number of distinct observation symbols."""
        return int(self.B.shape[1])


# ── State duration distribution ───────────────────────────────────────────────
# Paper §II.A eq. 5-6: in a standard Markov chain the probability of staying in
# state Sᵢ for exactly d steps is geometric:
#   p_i(d) = (a_{ii})^{d-1} (1 − a_{ii})
# Expected duration in state i: d̄ᵢ = 1/(1 − aᵢᵢ)  (paper eq. 6b)
# This geometric distribution is characteristic of HMMs; explicit duration models
# (HMM-D) relax this by allowing non-geometric duration densities.

def state_duration_pmf(self_transition_prob: float, d: int) -> float:
    """
    p_i(d) = a_{ii}^{d-1} (1 - a_{ii})  — geometric duration (paper eq. 5).
    d must be >= 1.
    """
    a_ii = self_transition_prob
    return (a_ii ** (d - 1)) * (1.0 - a_ii)


def expected_duration(self_transition_prob: float) -> float:
    """d̄_i = 1 / (1 - a_{ii})  (paper eq. 6b)."""
    return 1.0 / (1.0 - self_transition_prob)


# ── Problem 1: Forward algorithm (likelihood evaluation) ─────────────────────
# Paper §III.A: given λ and observation sequence O = (O₁,...,O_T), compute P(O|λ).
# Brute-force over all state sequences is O(N^T) — infeasible.
# Forward variable: α_t(i) = P(O₁,...,O_t, q_t=Sᵢ | λ)  (paper §III.A, eq. 19)
# Recursion:
#   α₁(i) = πᵢ bᵢ(O₁)
#   α_{t+1}(j) = [Σᵢ αₜ(i) aᵢⱼ] bⱼ(O_{t+1})
# P(O|λ) = Σᵢ α_T(i)

def forward_algorithm(hmm: HMM, observations: list[int]) -> tuple[np.ndarray, float]:
    """
    Forward algorithm: compute α matrix and P(O|λ) (paper §III.A).
    Returns (alpha, log_prob) where alpha is T×N.
    """
    T = len(observations)
    N = hmm.N
    alpha = np.zeros((T, N))
    # Initialisation (paper eq. 19a): α₁(i) = πᵢ bᵢ(O₁)
    alpha[0, :] = hmm.pi * hmm.B[:, observations[0]]
    # Induction (paper eq. 19b)
    for t in range(1, T):
        for j in range(N):
            alpha[t, j] = np.dot(alpha[t-1, :], hmm.A[:, j]) * hmm.B[j, observations[t]]
    # Termination (paper eq. 19c): P(O|λ) = Σᵢ α_T(i)
    log_prob = float(np.log(alpha[-1, :].sum() + 1e-300))
    return alpha, log_prob


# ── Backward algorithm ────────────────────────────────────────────────────────
# Paper §III.C: backward variable β_t(i) = P(O_{t+1},...,O_T | q_t=Sᵢ, λ)
# Initialisation: β_T(i) = 1 for all i.
# Recursion: β_t(i) = Σⱼ aᵢⱼ bⱼ(O_{t+1}) β_{t+1}(j)
# Used in Baum-Welch E-step.

def backward_algorithm(hmm: HMM, observations: list[int]) -> np.ndarray:
    """
    Backward algorithm: compute β matrix (paper §III.C).
    Returns beta: T×N array.
    """
    T = len(observations)
    N = hmm.N
    beta = np.zeros((T, N))
    beta[-1, :] = 1.0    # initialisation
    for t in range(T - 2, -1, -1):
        for i in range(N):
            beta[t, i] = np.sum(
                hmm.A[i, :] * hmm.B[:, observations[t+1]] * beta[t+1, :]
            )
    return beta


# ── Problem 2: Viterbi decoding (best state sequence) ────────────────────────
# Paper §III.B: find the most probable state sequence q* = (q₁*,...,q_T*).
# Viterbi variable: δ_t(i) = max_{q₁,...,q_{t-1}} P(q₁,...,q_t=Sᵢ, O₁,...,O_t | λ)
# Recursion:
#   δ₁(i) = πᵢ bᵢ(O₁)
#   δ_t(j) = max_i [δ_{t-1}(i) aᵢⱼ] bⱼ(O_t)
# Backtrack via ψ_t(j) = argmax_i [δ_{t-1}(i) aᵢⱼ].

class ViterbiResult(NamedTuple):
    best_path:   list[int]    # q* — most probable state sequence
    log_prob:    float        # log P(O, q* | λ)


def viterbi(hmm: HMM, observations: list[int]) -> ViterbiResult:
    """
    Viterbi algorithm for MAP state-sequence decoding (paper §III.B).
    """
    T = len(observations)
    N = hmm.N
    delta = np.zeros((T, N))
    psi   = np.zeros((T, N), dtype=int)   # paper: ψ_t(j) = argmax backpointer

    delta[0, :] = hmm.pi * hmm.B[:, observations[0]]
    for t in range(1, T):
        for j in range(N):
            scores       = delta[t-1, :] * hmm.A[:, j]
            psi[t, j]    = int(np.argmax(scores))
            delta[t, j]  = np.max(scores) * hmm.B[j, observations[t]]

    # Backtrack
    path    = [0] * T
    path[-1] = int(np.argmax(delta[-1, :]))
    for t in range(T - 2, -1, -1):
        path[t] = psi[t+1, path[t+1]]

    log_prob = float(np.log(delta[-1, path[-1]] + 1e-300))
    return ViterbiResult(best_path=path, log_prob=log_prob)


# ── Problem 3: Baum-Welch re-estimation (parameter learning) ──────────────────
# Paper §III.C: adjust λ = (A, B, π) to maximise P(O|λ) via EM.
# E-step quantities:
#   γ_t(i)    = P(q_t=Sᵢ | O, λ)          — posterior state occupancy (paper eq. 27)
#   ξ_t(i,j) = P(q_t=Sᵢ, q_{t+1}=Sⱼ | O, λ) — posterior transition (paper eq. 37)
# Re-estimation (M-step, paper eq. 40a-c):
#   π̄ᵢ    = γ₁(i)
#   āᵢⱼ   = Σ_t ξ_t(i,j) / Σ_t γ_t(i)
#   b̄ⱼ(k) = Σ_{t: O_t=v_k} γ_t(j) / Σ_t γ_t(j)

def baum_welch_estep(
    hmm: HMM,
    alpha: np.ndarray,   # T×N forward variables
    beta:  np.ndarray,   # T×N backward variables
    observations: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute γ (state occupancy) and ξ (transition occupancy) (paper §III.C).
    Returns (gamma T×N, xi T×N×N).
    """
    T = len(observations)
    N = hmm.N
    # γ_t(i) ∝ α_t(i) β_t(i)  (paper eq. 27)
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300

    # ξ_t(i,j) ∝ α_t(i) a_{ij} b_j(O_{t+1}) β_{t+1}(j)  (paper eq. 37)
    xi = np.zeros((T - 1, N, N))
    for t in range(T - 1):
        for i in range(N):
            for j in range(N):
                xi[t, i, j] = (
                    alpha[t, i]
                    * hmm.A[i, j]
                    * hmm.B[j, observations[t+1]]
                    * beta[t+1, j]
                )
        xi[t] /= xi[t].sum() + 1e-300   # normalise

    return gamma, xi


def baum_welch_mstep(
    gamma: np.ndarray,      # T×N
    xi:    np.ndarray,      # (T-1)×N×N
    observations: list[int],
    M_symbols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    M-step: re-estimate A, B, π (paper eq. 40a-c).
    Returns updated (pi_new, A_new, B_new).
    """
    N  = gamma.shape[1]
    pi_new = gamma[0, :]   # γ₁(i); paper eq. 40a

    A_new = xi.sum(axis=0)                                     # Σ_t ξ_t(i,j)
    A_new /= gamma[:-1, :].sum(axis=0, keepdims=True).T + 1e-300  # divide by Σ_t γ_t(i)

    B_new = np.zeros((N, M_symbols))
    for k in range(M_symbols):
        mask       = np.array([1.0 if obs == k else 0.0 for obs in observations])
        B_new[:, k] = (gamma * mask[:, np.newaxis]).sum(axis=0)
    B_new /= gamma.sum(axis=0, keepdims=True).T + 1e-300

    return pi_new, A_new, B_new


# ── HMM topology variants ──────────────────────────────────────────────────────
# Paper §IV: two common topologies:
#   Ergodic (fully connected): aᵢⱼ > 0 for all i, j — any state reachable from any other.
#   Left-right (Bakis model): aᵢⱼ = 0 for j < i — states only advance forward in time.
#   Left-right with skips: aᵢⱼ = 0 for j < i; j can skip states.
# Left-right models are natural for speech (phonemes progress in time).

def make_left_right_hmm(N: int, M_symbols: int) -> HMM:
    """
    Initialise a left-right (Bakis) HMM with uniform emission and
    uniform transition to same or next state.
    """
    A = np.zeros((N, N))
    for i in range(N - 1):
        A[i, i]   = 0.5    # self-loop
        A[i, i+1] = 0.5    # advance
    A[-1, -1] = 1.0        # absorbing final state
    B  = np.ones((N, M_symbols)) / M_symbols
    pi = np.zeros(N)
    pi[0] = 1.0    # always start in state 0 for left-right
    return HMM(A=A, B=B, pi=pi)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_forward_likelihood() -> None:
    # 3-state HMM from paper's weather example (§II.A)
    A = np.array([[0.4, 0.3, 0.3],
                  [0.2, 0.6, 0.2],
                  [0.1, 0.1, 0.8]])
    B = np.array([[0.9, 0.1],   # state 1 (rain) emits mostly rain obs
                  [0.6, 0.4],   # state 2 (cloudy)
                  [0.1, 0.9]])  # state 3 (sunny) emits mostly sun obs
    pi = np.array([0.3, 0.3, 0.4])
    hmm = HMM(A=A, B=B, pi=pi)
    obs = [0, 0, 1, 1, 0, 1, 0]   # encoded observation sequence
    alpha, lp = forward_algorithm(hmm, obs)
    assert alpha.shape == (7, 3)
    assert lp < 0.0   # log-probability is negative


def test_example_viterbi() -> None:
    A = np.array([[0.7, 0.3],
                  [0.4, 0.6]])
    B = np.array([[0.9, 0.1],
                  [0.2, 0.8]])
    pi = np.array([0.5, 0.5])
    hmm = HMM(A=A, B=B, pi=pi)
    obs = [0, 0, 1, 1, 0]
    result = viterbi(hmm, obs)
    assert len(result.best_path) == 5
    assert all(0 <= s < 2 for s in result.best_path)


def test_example_state_duration() -> None:
    # Expected duration in a state with self-transition 0.8
    d_bar = expected_duration(0.8)
    assert abs(d_bar - 5.0) < 1e-9   # 1/(1-0.8) = 5


def test_example_left_right() -> None:
    hmm = make_left_right_hmm(N=4, M_symbols=3)
    assert hmm.A[0, 2] == 0.0   # no skip in basic left-right
    assert hmm.A[0, 0] == 0.5
    assert hmm.A[0, 1] == 0.5
    assert hmm.pi[0] == 1.0


def test_example_baum_welch_one_step() -> None:
    A  = np.array([[0.7, 0.3], [0.4, 0.6]])
    B  = np.array([[0.9, 0.1], [0.2, 0.8]])
    pi = np.array([0.5, 0.5])
    hmm = HMM(A=A, B=B, pi=pi)
    obs = [0, 1, 0, 1]
    alpha, _ = forward_algorithm(hmm, obs)
    beta      = backward_algorithm(hmm, obs)
    gamma, xi = baum_welch_estep(hmm, alpha, beta, obs)
    pi_new, A_new, B_new = baum_welch_mstep(gamma, xi, obs, hmm.M_symbols)
    assert abs(pi_new.sum() - 1.0) < 1e-9
    assert np.allclose(A_new.sum(axis=1), 1.0, atol=1e-9)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: continuous observation densities (Gaussian mixture emissions) §IV.B —
#            the B matrix becomes a Gaussian mixture; structural idea is identical
#            but requires a different M-step formula
# uncovered: state duration modelling (HMM-D) §IV.C — explicitly models p_i(d)
#            rather than forcing geometric; requires modified forward/Viterbi
# uncovered: multiple observation sequences for training §V.C — straightforward
#            extension of Baum-Welch; γ and ξ are summed across sequences
# uncovered: isolated word recognition experiment §VI — application details; the
#            algorithmic machinery is fully covered above
# uncovered: connected word recognition with inter-word silence models §VII-VIII —
#            concatenation of individual word HMMs; architectural extension, not a
#            new algorithm
