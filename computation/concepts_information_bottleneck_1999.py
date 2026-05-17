"""
Tishby, Pereira, and Bialek (1999) — "The information bottleneck method"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np


# ── Core Problem: Relevant Information ───────────────────────────────────────
# §Introduction: Shannon intentionally excluded "meaning" or "relevance" from
# information theory. The IB method adds it back in a principled way.
#
# Key question: given signal X and "relevant" signal Y (the label/target),
# what is the minimum-description code for X that still preserves I(T̃; Y)?
#
# Formalized as: find T̃ (a compressed representation of X) such that:
#   - I(X; T̃) is minimized (compression / small code)
#   - I(T̃; Y) is maximized (relevance / prediction power)
#
# This squeezes X through a "bottleneck" formed by codewords T̃.

@dataclass(frozen=True)
class InformationBottleneckProblem:
    """
    The IB problem setup.
    X: source variable; Y: relevant variable (label/target); T̃: compressed representation.
    """
    description_X:  str   # e.g., "face images"
    description_Y:  str   # e.g., "person's name"
    description_Tx: str   # e.g., "compact face code"
    goal:           str   = "Find T̃ minimizing I(X;T̃) while maximizing I(T̃;Y)"


# ── Information-Theoretic Quantities ──────────────────────────────────────────

def entropy(p: np.ndarray) -> float:
    """
    Shannon entropy H(X) = -∑ p(x) log2 p(x).
    Used in all mutual information calculations.
    """
    p = p[p > 0]   # skip zero-probability events
    return float(-np.sum(p * np.log2(p)))


def mutual_information(p_xy: np.ndarray) -> float:
    """
    I(X; Y) = H(X) + H(Y) - H(X, Y) = ∑_xy p(x,y) log[ p(x,y) / (p(x)p(y)) ].
    Paper: mutual information is the measure used throughout the IB framework.
    """
    p_x  = p_xy.sum(axis=1)
    p_y  = p_xy.sum(axis=0)
    i_xy = 0.0
    for i in range(p_xy.shape[0]):
        for j in range(p_xy.shape[1]):
            if p_xy[i, j] > 0 and p_x[i] > 0 and p_y[j] > 0:
                i_xy += p_xy[i, j] * math.log2(p_xy[i, j] / (p_x[i] * p_y[j]))
    return i_xy


# ── IB Lagrangian (the variational principle) ─────────────────────────────────
# §"The information bottleneck": minimize the IB Lagrangian over the stochastic
# mapping p(t̃|x) (the "coding rule" or "encoder"):
#
#   L[p(t̃|x)] = I(X; T̃) - β · I(T̃; Y)
#
# β (inverse temperature / Lagrange multiplier) controls the compression-relevance trade-off:
#   β → 0: maximize compression (ignore Y; T̃ is trivial)
#   β → ∞: maximize I(T̃; Y) (T̃ = X; no compression)
#
# The IB curve traces achievable (I(X;T̃), I(T̃;Y)) pairs as β varies.

@dataclass
class IBLagrangian:
    """
    The variational objective for the IB method.
    The encoder p(t̃|x) is the object being optimized.
    """
    beta: float   # Lagrange multiplier / inverse temperature (paper: β)

    def evaluate(self, i_x_tx: float, i_tx_y: float) -> float:
        """
        L = I(X; T̃) - β · I(T̃; Y).
        Minimizing this over encoders gives the IB solution at trade-off β.
        """
        return i_x_tx - self.beta * i_tx_y


# ── Self-Consistent IB Equations ──────────────────────────────────────────────
# §"The information bottleneck": the optimal encoder p(t̃|x) satisfies
# three coupled self-consistent equations:
#
# (1) p(t̃|x) ∝ p(t̃) · exp(-β · D_KL[p(y|x) || p(y|t̃)])
#     The encoder is a "soft" assignment based on KL divergence to the centroid p(y|t̃).
#
# (2) p(t̃) = ∑_x p(x) p(t̃|x)
#     Marginal of the compressed representation.
#
# (3) p(y|t̃) = ∑_x p(y|x) p(x|t̃)
#     The decoder — what Y looks like given the codeword T̃.
#
# These generalize the Blahut-Arimoto (BA) algorithm for rate-distortion.

def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    KL divergence D_KL[p || q] = ∑ p(y) log(p(y)/q(y)).
    Used in the IB encoder update equation (eq. 1 above).
    q must have support wherever p has support.
    """
    result = 0.0
    for pi, qi in zip(p, q):
        if pi > 0:
            if qi <= 0:
                return float("inf")   # undefined
            result += pi * math.log2(pi / qi)
    return result


def ib_encoder_update(
    p_y_given_x:  np.ndarray,   # shape (|X|, |Y|)
    p_y_given_tx: np.ndarray,   # shape (|T̃|, |Y|): current decoder
    p_tx:         np.ndarray,   # shape (|T̃|,): current marginal
    beta:         float,
) -> np.ndarray:
    """
    Update the encoder p(t̃|x) given current decoder and marginal (IB eq. 1).
    p(t̃|x) ∝ p(t̃) · exp(-β · D_KL[p(y|x) || p(y|t̃)])
    Returns shape (|X|, |T̃|).
    """
    n_x, n_y = p_y_given_x.shape
    n_tx     = p_y_given_tx.shape[0]
    log_encoder = np.zeros((n_x, n_tx))

    for xi in range(n_x):
        for ti in range(n_tx):
            kl = kl_divergence(p_y_given_x[xi], p_y_given_tx[ti])
            log_encoder[xi, ti] = math.log(p_tx[ti] + 1e-300) - beta * kl

    # normalize over t̃ for each x (log-sum-exp for numerical stability)
    log_encoder -= log_encoder.max(axis=1, keepdims=True)
    encoder = np.exp(log_encoder)
    encoder /= encoder.sum(axis=1, keepdims=True)
    return encoder


def ib_marginal_update(
    p_x:      np.ndarray,   # shape (|X|,)
    encoder:  np.ndarray,   # shape (|X|, |T̃|)
) -> np.ndarray:
    """Update p(t̃) = ∑_x p(x) p(t̃|x) (IB eq. 2). Returns shape (|T̃|,)."""
    result: np.ndarray = p_x @ encoder   # (|X|,) · (|X|, |T̃|) → (|T̃|,)
    return result


def ib_decoder_update(
    p_x:         np.ndarray,   # shape (|X|,)
    p_y_given_x: np.ndarray,   # shape (|X|, |Y|)
    encoder:     np.ndarray,   # shape (|X|, |T̃|)
    p_tx:        np.ndarray,   # shape (|T̃|,)
) -> np.ndarray:
    """
    Update p(y|t̃) = ∑_x p(y|x) p(x|t̃) (IB eq. 3).
    Uses Bayes: p(x|t̃) = p(t̃|x) p(x) / p(t̃).
    Returns shape (|T̃|, |Y|).
    """
    n_tx = encoder.shape[1]
    n_y  = p_y_given_x.shape[1]
    decoder = np.zeros((n_tx, n_y))

    for ti in range(n_tx):
        if p_tx[ti] > 0:
            p_x_given_tx = encoder[:, ti] * p_x / p_tx[ti]  # p(x|t̃)
            decoder[ti]  = p_x_given_tx @ p_y_given_x
    return decoder


# ── IB Algorithm (Blahut-Arimoto generalization) ─────────────────────────────
# §"The information bottleneck": the BA algorithm is generalized by replacing
# the rate-distortion distortion measure d(x, x̃) with the emergent distortion
# D_KL[p(y|x) || p(y|t̃)].
# The algorithm alternates between encoder, marginal, and decoder updates until convergence.

@dataclass
class IBSolution:
    """Result of the IB algorithm at a specific β value."""
    beta:      float
    encoder:   np.ndarray   # p(t̃|x), shape (|X|, |T̃|)
    decoder:   np.ndarray   # p(y|t̃), shape (|T̃|, |Y|)
    p_tx:      np.ndarray   # p(t̃), shape (|T̃|,)
    i_x_tx:    float        # I(X; T̃) — compression cost
    i_tx_y:    float        # I(T̃; Y) — relevance preserved


def ib_algorithm(
    p_x:          np.ndarray,   # shape (|X|,)
    p_y_given_x:  np.ndarray,   # shape (|X|, |Y|)
    n_tx:         int,           # number of codewords |T̃|
    beta:         float,
    n_iter:       int = 100,
) -> IBSolution:
    """
    Blahut-Arimoto generalization for the information bottleneck (§paper).
    Alternates encoder/marginal/decoder updates until convergence.
    """
    n_x, n_y = p_y_given_x.shape

    # initialize: uniform encoder and decoder
    encoder = np.ones((n_x, n_tx)) / n_tx
    p_tx    = np.ones(n_tx) / n_tx
    decoder = np.ones((n_tx, n_y)) / n_y

    for _ in range(n_iter):
        encoder = ib_encoder_update(p_y_given_x, decoder, p_tx, beta)
        p_tx    = ib_marginal_update(p_x, encoder)
        decoder = ib_decoder_update(p_x, p_y_given_x, encoder, p_tx)

    # compute final mutual informations
    # I(X; T̃) computed from the joint p(x, t̃) = p(x) p(t̃|x)
    p_x_tx = (p_x[:, None] * encoder)   # shape (|X|, |T̃|)
    i_x_tx = mutual_information(p_x_tx)

    # I(T̃; Y) computed from p(t̃, y) = p(t̃) p(y|t̃)
    p_tx_y = (p_tx[:, None] * decoder)  # shape (|T̃|, |Y|)
    i_tx_y = mutual_information(p_tx_y)

    return IBSolution(beta=beta, encoder=encoder, decoder=decoder,
                      p_tx=p_tx, i_x_tx=i_x_tx, i_tx_y=i_tx_y)


# ── IB Curve: Rate-Relevance Trade-Off ───────────────────────────────────────
# §"The information bottleneck": varying β traces a curve in the
# (I(X;T̃), I(T̃;Y)) plane — the Information Plane.
# β=0 → point (0, 0): trivial code, no relevance.
# β→∞ → point (I(X;Y), I(X;Y)): T̃=X, full relevance at full cost.
# The curve is convex; optimal representations lie on the curve.

class IBPoint(NamedTuple):
    beta:   float
    i_x_tx: float   # compression (x-axis: "rate")
    i_tx_y: float   # relevance  (y-axis: "accuracy")


# ── Connection to Rate-Distortion Theory ──────────────────────────────────────
# §Introduction: the IB method is a generalization of rate-distortion theory.
# In rate-distortion: distortion measure d(x, x̃) is fixed by the designer.
# In IB: the distortion measure D_KL[p(y|x) || p(y|t̃)] EMERGES from the
# joint statistics of X and Y.
# This makes IB a framework for "relevant" compression without hand-choosing distortion.

@dataclass(frozen=True)
class RateDistortionComparison:
    rate_distortion:   str
    information_bottleneck: str

RD_VS_IB = RateDistortionComparison(
    rate_distortion        = "Minimize I(X; X̃) subject to E[d(x, x̃)] ≤ D; distortion d fixed by designer",
    information_bottleneck = "Minimize I(X; T̃) subject to I(T̃; Y) ≥ R; distortion emerges as KL(p(y|x) || p(y|t̃))",
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_mutual_information_binary() -> None:
    # Small 2×2 joint distribution; verify I(X;Y) computation
    p_xy = np.array([[0.4, 0.1], [0.1, 0.4]])   # correlated binary variables
    i_xy = mutual_information(p_xy)
    assert i_xy > 0.0   # correlated variables have positive MI
    assert i_xy <= 1.0  # MI ≤ min(H(X), H(Y)) ≤ 1 bit for binary


def test_example_kl_divergence() -> None:
    # KL divergence: 0 iff p == q; positive otherwise
    p = np.array([0.5, 0.5])
    q = np.array([0.5, 0.5])
    assert kl_divergence(p, q) == 0.0
    q2 = np.array([0.9, 0.1])
    assert kl_divergence(p, q2) > 0.0


def test_example_ib_problem_formulation() -> None:
    # Verify problem setup connects source, relevance variable, and compressed code
    prob = InformationBottleneckProblem(
        description_X  = "face images",
        description_Y  = "person's name",
        description_Tx = "compact face code",
    )
    assert "I(X;T̃)" in prob.goal or "I(X" in prob.goal


def test_example_ib_algorithm_small() -> None:
    # Run IB on a tiny 3-source, 2-label problem
    p_x         = np.array([1/3, 1/3, 1/3])
    p_y_given_x = np.array([[0.9, 0.1],   # x=0 strongly predicts y=0
                             [0.5, 0.5],   # x=1 is uninformative
                             [0.1, 0.9]])  # x=2 strongly predicts y=1
    sol = ib_algorithm(p_x, p_y_given_x, n_tx=2, beta=5.0, n_iter=50)
    # With β=5: T̃ should separate predictive x-values from non-predictive ones
    assert sol.i_tx_y >= 0.0
    assert sol.i_x_tx >= 0.0
    assert sol.i_tx_y <= mutual_information(p_x[:, None] * p_y_given_x) + 1e-6


def test_example_lagrangian_trade_off() -> None:
    # β controls the compression–relevance trade-off
    low_beta  = IBLagrangian(beta=0.1)
    high_beta = IBLagrangian(beta=10.0)
    i_x_tx, i_tx_y = 0.8, 0.6
    # Lower β penalizes relevance less → lower L; higher β rewards relevance more
    assert low_beta.evaluate(i_x_tx, i_tx_y) > high_beta.evaluate(i_x_tx, i_tx_y)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: deterministic annealing variant of IB — the paper mentions
#            phase transitions and bifurcations as β increases; requires
#            tracking multiple solutions across β values
# uncovered: soft vs. hard clustering interpretation — IB unifies rate-distortion
#            and clustering; soft assignments become hard at β → ∞
# uncovered: applications to word clustering, visual features, neural coding —
#            the paper promises "described in detail elsewhere"; these are
#            domain-specific applications of the framework
# uncovered: IB for continuous variables — the paper focuses on discrete X and Y;
#            the continuous extension requires different techniques (variational IB)
