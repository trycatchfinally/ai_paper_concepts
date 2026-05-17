"""
Jordan, Ghahramani, Jaakkola, and Saul (1999) — "An Introduction to Variational
Methods for Graphical Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from dataclasses import dataclass, field
from typing import Callable


# ── Graphical model joint distributions ───────────────────────────────────────
# Paper §2: two types of graphical models.
# Directed (Bayesian network): joint = Π_i P(Sᵢ | S_{π(i)}), where π(i) = parents.
# Undirected (Markov random field): joint ∝ Π_C φ_C(C), product over clique potentials.
# Partition function Z = Σ_{x} Π_C φ_C(x_C) normalises the undirected case.

@dataclass
class DirectedGraphicalModel:
    """
    Bayesian network: joint = product of local conditional probabilities.
    cpds[i](config) = P(Sᵢ | S_{parents(i)}) for a given configuration.
    """
    node_names: list[str]
    parents:    dict[str, list[str]]   # node → list of parent names
    cpds:       dict[str, Callable[[dict[str, int]], float]]  # node → P(node | parents config)


@dataclass
class UndirectedGraphicalModel:
    """
    Markov random field: joint ∝ Π clique potentials.
    potentials[clique] maps configuration tuples to non-negative reals.
    """
    node_names: list[str]
    cliques:    list[tuple[str, ...]]
    potentials: dict[tuple[str, ...], Callable[[tuple[int, ...]], float]]


# ── Exact inference intractability ────────────────────────────────────────────
# Paper §2-3: the junction tree algorithm runs in time exponential in the size of the
# largest clique in the triangulated moral graph.
# For several important model classes the maximal clique is prohibitively large:
#   QMR-DT bipartite model: median maximal clique ~151 nodes (§3.1)
#   Neural networks: clique size O(2^N) where N = hidden units in a layer (§3.2)
#   Factorial HMMs: clique size O(N^{M+1}) for M chains (§3.5)
# Variational methods replace exact inference with a tractable optimisation problem.

@dataclass
class ModelComplexity:
    """
    Records the triangulated clique size and corresponding inference complexity.
    Illustrates why exact inference is infeasible for models in §3.
    """
    model_name:       str
    max_clique_size:  int       # nodes in largest clique after triangulation
    state_size:       int       # number of states per discrete node
    inference_cost:   float     # state_size ^ max_clique_size

    @classmethod
    def qmr_dt(cls) -> "ModelComplexity":
        """§3.1: QMR-DT medical diagnosis database."""
        size = 152
        return cls("QMR-DT", max_clique_size=size, state_size=2, inference_cost=2.0**size)

    @classmethod
    def sigmoid_belief_net(cls, n_hidden: int) -> "ModelComplexity":
        """§3.2: layered sigmoid belief network."""
        return cls("SBN", max_clique_size=n_hidden, state_size=2, inference_cost=2.0**n_hidden)


# ── Variational lower bound ────────────────────────────────────────────────────
# Paper §4: variational methods introduce a simpler distribution Q(H; ξ) to
# approximate the true posterior P(H|E).  By Jensen's inequality:
#   log P(E) ≥ E_Q[log P(H,E)] − E_Q[log Q(H; ξ)]
#            = L(ξ)   — the evidence lower bound (ELBO)
# Maximising L(ξ) over variational parameters ξ brings Q close to the true posterior
# (in KL divergence: KL[Q||P(·|E)] is minimised when L(ξ) is maximised).

def elbo(
    log_joint: Callable[[dict[str, int]], float],   # log P(H, E) for a complete config
    log_q:     Callable[[dict[str, int]], float],   # log Q(H; ξ) for the variational dist
    samples:   list[dict[str, int]],                # Monte Carlo samples from Q
) -> float:
    """
    Monte Carlo estimate of the ELBO = E_Q[log P(H,E)] − E_Q[log Q(H;ξ)].
    In practice both expectations are computed analytically for tractable Q.
    """
    total = 0.0
    for h in samples:
        total += log_joint(h) - log_q(h)
    return total / len(samples)


# ── Mean field approximation ──────────────────────────────────────────────────
# Paper §5: the mean field (naive) approximation assumes Q factorises:
#   Q(H; μ) = Π_i q_i(Hᵢ; μᵢ)
# This makes the ELBO tractable; self-consistency fixed-point equations determine μ.
# For the Boltzmann machine (§3.3): q_i(Hᵢ=1) = μᵢ, and the mean field update is:
#   μᵢ ← σ(Σ_j θᵢⱼ μⱼ + θᵢ₀)   where σ is the logistic function.
# Mean field gives a lower bound on log P(E) (paper §4).

def logistic(x: float) -> float:
    """Logistic (sigmoid) function σ(x) = 1/(1+e^{-x})."""
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class MeanFieldBoltzmann:
    """
    Mean field approximation for a Boltzmann machine (paper §5, §3.3).
    θ_ij: pairwise weights; θ_i0: bias for node i.
    μ: variational parameters — marginal probabilities P(Sᵢ=1) under Q.
    """
    theta_pair: np.ndarray   # N×N symmetric weight matrix (θᵢⱼ = 0 for non-edges)
    theta_bias: np.ndarray   # N-vector of bias weights
    mu:         np.ndarray   # N-vector; μᵢ = Q(Sᵢ=1)

    def update_all(self, n_iters: int = 20) -> None:
        """
        Mean field fixed-point iteration (paper §5):
        μᵢ ← σ(Σⱼ θᵢⱼ μⱼ + θᵢ₀)  for all i, repeatedly.
        Converges to a local maximum of the ELBO.
        """
        for _ in range(n_iters):
            for i in range(len(self.mu)):
                activation = float(np.dot(self.theta_pair[i, :], self.mu)) + float(self.theta_bias[i])
                self.mu[i] = logistic(activation)

    def lower_bound(self) -> float:
        """
        ELBO under mean field factorisation (analytic for Boltzmann machine).
        L(μ) = (1/2) Σᵢⱼ θᵢⱼ μᵢ μⱼ + Σᵢ θᵢ₀ μᵢ − Σᵢ [μᵢ log μᵢ + (1−μᵢ)log(1−μᵢ)]
        (binary entropy term is the variational entropy).
        """
        energy = 0.5 * float(self.mu @ self.theta_pair @ self.mu) + float(self.theta_bias @ self.mu)
        entropy = 0.0
        for mu_i in self.mu:
            if 0.0 < mu_i < 1.0:
                entropy -= mu_i * np.log(mu_i) + (1.0 - mu_i) * np.log(1.0 - mu_i)
        return energy + entropy


# ── Convex duality framework ───────────────────────────────────────────────────
# Paper §4 (general framework): variational transformations are derived from
# the convex conjugate (Fenchel dual) of non-linear functions.
# For a convex function f, its conjugate is f*(λ) = sup_x [λx − f(x)].
# This allows replacement of intractable non-linear terms with linear upper/lower bounds:
#   f(x) = sup_λ [λx − f*(λ)]   (convex duality)
# The logistic sigmoid can be bounded this way; the noisy-OR model (§3.1) uses
# the same trick to convert the non-linear coupling into a linear bound.

def convex_conjugate_bound(
    f_star: Callable[[float], float],   # f*(λ): conjugate function
    lambda_val: float,                  # variational parameter λ
    x: float,                           # argument at which to evaluate
) -> float:
    """
    f(x) ≥ λx − f*(λ) for any λ (variational lower bound from convex duality).
    Equality holds when λ = ∂f(x)/∂x (the primal-dual optimality condition).
    """
    return lambda_val * x - f_star(lambda_val)


# ── Factorial HMM variational approximation ──────────────────────────────────
# Paper §5.3: for a factorial HMM (§3.5) with M chains, exact inference is
# O(N^{M+1} T) — exponential in M.
# The mean field approximation decouples the chains: Q = Π_m Q_m(chain m).
# Each chain is then treated as an independent HMM; updates are coupled through
# mean field terms involving the other chains' μ values.
# This reduces inference to O(M N² T).

@dataclass
class FactorialHMMVariational:
    """
    Variational parameters for a factorial HMM with M chains (paper §5.3).
    Each chain m has marginal state probabilities γ[m,t,i] = Q(X_t^{(m)} = i).
    """
    M: int           # number of chains
    T: int           # sequence length
    N: int           # states per chain
    gamma: np.ndarray = field(default_factory=lambda: np.empty(0))  # M×T×N

    def __post_init__(self) -> None:
        if self.gamma.size == 0:
            self.gamma = np.ones((self.M, self.T, self.N)) / self.N


# ── Sigmoid belief network (§3.2, §6.1) ──────────────────────────────────────
# P(Sᵢ=1 | S_{parents}) = σ(Σⱼ θᵢⱼ Sⱼ + θᵢ₀)  (Neal 1992; paper §3.2)
# Variational approximation replaces the logistic function with a tractable bound
# using the convex duality trick: introduces per-node variational parameters ξᵢ.
# The resulting lower bound is quadratic in the hidden states → tractable E-step.

@dataclass
class SigmoidBeliefNetVariational:
    """
    Variational parameters for sigmoid belief network inference (paper §6.1).
    xi[i]: local variational parameter per node; determines the quadratic bound.
    """
    node_names: list[str]
    xi:         dict[str, float]   # variational parameters ξᵢ per node
    mu:         dict[str, float]   # approximate marginals μᵢ = Q(Sᵢ=1)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_mean_field_boltzmann() -> None:
    # 4-node Boltzmann machine; run mean field iterations; check ELBO ≥ naïve lower bound
    N = 4
    theta_pair = np.array([
        [0.0,  0.3,  0.1, -0.2],
        [0.3,  0.0,  0.2,  0.1],
        [0.1,  0.2,  0.0,  0.4],
        [-0.2, 0.1,  0.4,  0.0],
    ])
    theta_bias = np.array([0.1, -0.1, 0.2, 0.0])
    mf = MeanFieldBoltzmann(
        theta_pair=theta_pair,
        theta_bias=theta_bias,
        mu=np.full(N, 0.5),
    )
    lb_before = mf.lower_bound()
    mf.update_all(n_iters=30)
    lb_after = mf.lower_bound()
    assert lb_after >= lb_before - 1e-9   # ELBO non-decreasing under fixed-point updates


def test_example_qmr_complexity() -> None:
    # QMR-DT model: 151 node maximal clique → inference cost 2^151 (paper §3.1)
    qmr = ModelComplexity.qmr_dt()
    assert qmr.inference_cost > 1e40   # astronomically large


def test_example_factorial_hmm_init() -> None:
    # Factorial HMM with 3 chains, 5 time steps, 4 states per chain
    fhmm = FactorialHMMVariational(M=3, T=5, N=4)
    assert fhmm.gamma.shape == (3, 5, 4)
    assert np.allclose(fhmm.gamma.sum(axis=2), 1.0)   # marginals sum to 1


def test_example_elbo_from_samples() -> None:
    # Toy ELBO estimate using simple distributions; just checks the function runs
    def log_joint(h: dict[str, int]) -> float:
        return -float(sum(h.values()))   # dummy

    def log_q(h: dict[str, int]) -> float:
        return -float(len(h)) * 0.5    # dummy

    samples = [{"A": 0, "B": 1}, {"A": 1, "B": 0}, {"A": 0, "B": 0}]
    lb = elbo(log_joint, log_q, samples)
    assert isinstance(lb, float)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: expectation propagation (§7, future directions) — EP passes moments
#            rather than ELBO parameters; not described in detail in this paper
# uncovered: variational EM for learning (§6) — the full treatment requires
#            differentiating the ELBO with respect to model parameters; the
#            paper derives this but it is a straightforward extension of the above
# uncovered: junction tree as exact subroutine within variational algorithm —
#            the paper shows how junction tree computations appear inside
#            structured variational methods (§5 structured mean field); the
#            code structures for both are covered separately
# uncovered: QMR-DT noisy-OR variational bound (§6.4) — requires careful algebra
#            for the specific noisy-OR potential; the convex duality framework
#            above captures the general idea
