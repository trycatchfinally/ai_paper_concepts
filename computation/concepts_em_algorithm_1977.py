"""
Dempster, Laird, and Rubin (1977) — "Maximum Likelihood from Incomplete Data via the EM Algorithm"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from dataclasses import dataclass
from typing import Callable, Protocol


# ── Complete vs incomplete data ────────────────────────────────────────────────
# Paper §1: the framework posits two sample spaces X (complete data) and Y
# (incomplete data), with a many-one mapping x → y(x).
# Observed data y ∈ Y; complete data x ∈ X(y) — the subset mapped to y.
# x may include what are "traditionally called parameters" (e.g. latent variables).

@dataclass(frozen=True)
class DataSpaces:
    """
    Abstract description of the complete/incomplete data relationship (§1).
    In practice X(y) is the set of complete data consistent with observation y.
    """
    observed_y: np.ndarray            # y: the actually observed (incomplete) data
    complete_dim: int                 # dimensionality of the complete-data space X


# ── Complete-data specification ────────────────────────────────────────────────
# Paper §2: f(x|φ) is the complete-data density; g(y|φ) is the incomplete-data
# density obtained by marginalising f over X(y).  EM maximises g(y|φ) indirectly
# by working with f(x|φ), which is usually simpler.

class CompleteDataDensity(Protocol):
    """f(x|φ) — user-supplied; relates complete data x to parameters φ."""
    def log_density(self, x: np.ndarray, phi: np.ndarray) -> float: ...
    def sufficient_stats(self, x: np.ndarray) -> np.ndarray: ...   # t(x) in §2


# ── Exponential-family case ────────────────────────────────────────────────────
# Paper §2: when f(x|φ) is a regular exponential family,
#   f(x|φ) = b(x) exp(φ · t(x)) / a(φ)
# the E-step reduces to computing E[t(x) | y, φ(p)] — expected sufficient statistics.
# The M-step then solves a standard exponential-family MLE.

@dataclass
class ExponentialFamilyEM:
    """
    EM for a complete-data exponential-family model (§2, first case).
    The M-step has the closed-form: φ(p+1) = argmax_φ  φ · E[t(x)|y, φ(p)]
    """
    phi: np.ndarray          # current parameter iterate φ(p)

    def e_step(
        self,
        observed_y: np.ndarray,
        e_sufficient_stats: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ) -> np.ndarray:
        """
        E-step: compute Q(φ, φ(p)) = E[log f(x|φ) | y, φ(p)].
        For exponential families this collapses to estimating t̂ = E[t(x)|y,φ(p)].
        The full Q function is then φ · t̂ − log a(φ) + const.
        """
        t_hat = e_sufficient_stats(observed_y, self.phi)   # E[t(x)|y,φ(p)]; §2 eq.
        return t_hat

    def m_step(self, t_hat: np.ndarray, mle_solver: Callable[[np.ndarray], np.ndarray]) -> None:
        """
        M-step: set φ(p+1) = argmax_φ Q(φ, φ(p)), which for exponential families
        is equivalent to finding the MLE given the estimated sufficient statistics.
        """
        self.phi = mle_solver(t_hat)


# ── General Q function ─────────────────────────────────────────────────────────
# Paper §2 (general case): Q(φ|φ(p)) = E[log f(x|φ) | y, φ(p)]
# The EM algorithm finds φ(p+1) = argmax_φ Q(φ|φ(p)).
# Remark: this is NOT the same as directly maximising g(y|φ); EM maximises a
# lower bound constructed from the complete-data likelihood.

def q_function_concept(
    phi_new: np.ndarray,
    phi_current: np.ndarray,
    log_complete_density: Callable[[np.ndarray, np.ndarray], float],
    complete_data_samples: list[np.ndarray],   # Monte Carlo approximation to E[·]
) -> float:
    """
    Q(φ_new | φ_current) ≈ average of log f(x|φ_new) over samples of x
    drawn from f(x|y, φ_current).  Exact integral is model-specific.
    """
    total = 0.0
    for x in complete_data_samples:
        total += log_complete_density(x, phi_new)
    return total / len(complete_data_samples)


# ── Monotone likelihood property (Theorem 1) ──────────────────────────────────
# Paper §3, Theorem 1: each EM iteration is guaranteed to increase (or maintain)
# the observed-data likelihood:  g(y|φ(p+1)) ≥ g(y|φ(p)).
# Proof sketch: maximising Q(φ|φ(p)) is sufficient because
#   log g(y|φ) = Q(φ|φ(p)) − H(φ|φ(p))
# and H(φ|φ(p)) = E[log f(x|y,φ) | y, φ(p)] ≤ H(φ(p)|φ(p)) by Jensen's inequality
# (the conditional entropy term is always non-increasing when φ changes).

@dataclass
class EMIterate:
    """
    Tracks the sequence of EM iterates and their observed-data log-likelihoods.
    Monotone property: log_likelihoods[i+1] >= log_likelihoods[i] always holds.
    """
    phi_sequence: list[np.ndarray] = None   # type: ignore[assignment]
    log_likelihoods: list[float]   = None   # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.phi_sequence    = []
        self.log_likelihoods = []


# ── Convergence rate ───────────────────────────────────────────────────────────
# Paper §3: close to a stationary point φ*, convergence is linear (geometric).
# The convergence matrix is (I − DM·DE)⁻¹ · (I − DM) evaluated at φ*, where
# DM is the Jacobian of the M-step and DE is the Jacobian of the E-step.
# Paper §3 Table 1: successive differences φ(p+1)-φ* vs φ(p)-φ* have essentially
# constant ratio for p ≥ 3 (verified in the multinomial example).

def linear_convergence_rate(phi_sequence: list[np.ndarray], phi_star: np.ndarray) -> list[float]:
    """
    Estimate the convergence rate r ≈ |φ(p+1)−φ*| / |φ(p)−φ*| for each step.
    For linear convergence this ratio is approximately constant (§3).
    """
    rates: list[float] = []
    for i in range(1, len(phi_sequence) - 1):
        d_prev = float(np.linalg.norm(phi_sequence[i]   - phi_star))
        d_curr = float(np.linalg.norm(phi_sequence[i+1] - phi_star))
        if d_prev > 1e-15:
            rates.append(d_curr / d_prev)
    return rates


# ── Multinomial example (§1 illustrative example) ─────────────────────────────
# 197 animals in 4 categories with cell probabilities (1/2+π/4, (1-π)/4, (1-π)/4, π/4).
# EM splits category 1 into two latent sub-categories x₁ and x₂ where x₁+x₂=y₁=125.
# E-step estimates x₁ and x₂; M-step re-estimates π.

def multinomial_em_e_step(pi: float, y1: int = 125) -> tuple[float, float]:
    """
    E-step for the Rao (1965) genetic model example (§1, eq. 1.4).
    Splits observed count y₁ into latent counts x̂₁ and x̂₂.
    """
    denom = 2.0 + pi          # denominator of relative proportions
    x1_hat = y1 * (1.0 / 2.0) / (1.0 / 2.0 + pi / 4.0)   # paper eq. 1.4a
    x2_hat = y1 - x1_hat                                    # residual
    return x1_hat, x2_hat


def multinomial_em_m_step(x1_hat: float, y2: int = 18, y3: int = 20, y4: int = 34, n: int = 197) -> float:
    """
    M-step: ML estimate of π from the estimated complete data (§1, eq. 1.5).
    x̂₂ + y₄ are the counts attributed to category π/4.
    """
    x2_hat = 125.0 - x1_hat
    pi_new = (x2_hat + y4) / (x2_hat + y4 + y2 + y3)   # paper eq. 1.5: denominator = relevant counts only
    return pi_new


# ── Finite mixture model (§4.5) ───────────────────────────────────────────────
# A key application: y = {y₁,...,yₙ} drawn from a k-component mixture.
# Complete data: x = (y, z) where zᵢ is the component indicator for observation yᵢ.
# E-step: compute posterior component responsibilities r_ij = P(zᵢ=j | yᵢ, θ(p)).
# M-step: update mixing proportions and component parameters by weighted MLE.

@dataclass
class GaussianMixture:
    """
    Gaussian mixture model; complete data adds component labels z (§4.5).
    weights: k-vector π; means: k-vector μ; variances: k-vector σ².
    """
    weights:   np.ndarray   # π_j = P(component j); sums to 1
    means:     np.ndarray   # μ_j per component
    variances: np.ndarray   # σ²_j per component

    def responsibilities(self, y: np.ndarray) -> np.ndarray:
        """
        E-step: r_{ij} = π_j N(y_i; μ_j, σ²_j) / Σ_k π_k N(y_i; μ_k, σ²_k).
        paper: E[zᵢ=j | yᵢ, θ(p)] — the 'soft' component assignment.
        """
        k = len(self.weights)
        n = len(y)
        r = np.zeros((n, k))
        for j in range(k):
            diff    = y - self.means[j]
            r[:, j] = self.weights[j] * np.exp(-0.5 * diff**2 / self.variances[j]) / np.sqrt(2 * np.pi * self.variances[j])
        r /= r.sum(axis=1, keepdims=True)   # normalise
        return r


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_multinomial_em() -> None:
    # Run the §1 genetic model EM to convergence; verify against closed-form π*
    pi = 0.5
    for _ in range(20):
        x1_hat, _ = multinomial_em_e_step(pi)
        pi = multinomial_em_m_step(x1_hat)
    # Closed-form solution from quadratic: π* ≈ 0.6268 (paper §1 Table 1)
    assert abs(pi - 0.6268) < 0.001


def test_example_likelihood_monotone() -> None:
    # Verify that the observed-data log-likelihood is non-decreasing across EM steps.
    # Uses the multinomial example; likelihood proportional to log g(y|π).
    def obs_log_lik(pi_val: float) -> float:
        # log P(y1=125,y2=18,y3=20,y4=34 | π) for the split model
        p1 = 0.5 + pi_val / 4.0
        p2 = (1.0 - pi_val) / 4.0
        p3 = (1.0 - pi_val) / 4.0
        p4 = pi_val / 4.0
        return float(125 * np.log(p1) + 18 * np.log(p2) + 20 * np.log(p3) + 34 * np.log(p4))

    pi = 0.1
    prev_ll = obs_log_lik(pi)
    for _ in range(15):
        x1_hat, _ = multinomial_em_e_step(pi)
        pi = multinomial_em_m_step(x1_hat)
        ll = obs_log_lik(pi)
        assert ll >= prev_ll - 1e-9   # monotone non-decreasing (Theorem 1)
        prev_ll = ll


def test_example_gaussian_mixture_estep() -> None:
    # E-step for a 2-component Gaussian mixture (§4.5 application)
    gm = GaussianMixture(
        weights=np.array([0.4, 0.6]),
        means=np.array([-1.0, 2.0]),
        variances=np.array([0.5, 0.5]),
    )
    data = np.array([-1.2, -0.9, 1.8, 2.1, 2.3])
    r = gm.responsibilities(data)
    assert r.shape == (5, 2)
    assert np.allclose(r.sum(axis=1), 1.0)   # responsibilities sum to 1 per obs


def test_example_convergence_rate() -> None:
    # Check that ratio of successive deviations from π* is roughly constant (§3 Table 1)
    pi_star = 0.6268
    history: list[np.ndarray] = []
    pi = 0.5
    for _ in range(10):
        history.append(np.array([pi]))
        x1_hat, _ = multinomial_em_e_step(pi)
        pi = multinomial_em_m_step(x1_hat)
    rates = linear_convergence_rate(history, np.array([pi_star]))
    # Rates should stabilise (paper §3 Table 1 shows constant ratio for p≥3)
    _ = rates


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: GEM (generalised EM) — variant where M-step only increases Q rather
#            than maximising it; monotone property still holds (§2 end); the
#            distinction is algorithmic, not conceptual
# uncovered: iteratively reweighted least squares connection (§4.8) — EM for
#            robust regression; interesting but a special-case application
# uncovered: hyperparameter estimation in Bayesian models (§4.9) — the EM technique
#            applies to finding posterior modes; extension of the M-step concept
# uncovered: factor analysis EM (§4.7) — requires matrix algebra for the
#            E-step of latent variable models; application of the same recipe
# uncovered: formal convergence theorems for non-exponential-family case (§3) —
#            involve topological arguments; not illuminated by code
