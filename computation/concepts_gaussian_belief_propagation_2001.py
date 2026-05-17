"""
Weiss and Freeman (2001) — "Correctness of Belief Propagation in Gaussian
Graphical Models of Arbitrary Topology"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── Problem setting ────────────────────────────────────────────────────────────
# Paper §1: Pearl's belief propagation is exact on singly connected graphs (trees).
# On graphs with loops ("loopy belief propagation"), empirical results showed
# surprisingly good performance (Turbo codes, LDPC codes, image segmentation).
# This paper provides the first theoretical analysis for arbitrary-topology graphs
# when nodes describe jointly Gaussian random variables.

# ── Gaussian graphical model ───────────────────────────────────────────────────
# Paper §1: the joint distribution of (x, y) — hidden x and observed y — is:
#   P(z) ∝ exp(−½ zᵀ V z)   where z = (x; y) and V is the precision matrix.
# The joint is parameterised by pairwise potentials φᵢⱼ(xᵢ,xⱼ) and local likelihoods
# φᵢᵢ(xᵢ,yᵢ), encoded in V.

@dataclass
class GaussianGraphicalModel:
    """
    Jointly Gaussian undirected model with pairwise potentials (paper §1).
    V: precision matrix of the joint (x, y) distribution; n×n positive definite.
    V is partitioned as [[V_xx, V_xy], [V_yx, V_yy]].
    The posterior mean of x given y is: μ_x|y = −V_xx⁻¹ V_xy y (paper eq. 1).
    The posterior covariance is: C_x|y = V_xx⁻¹ (paper eq. after eq. 1).
    """
    V_xx: np.ndarray   # n×n: precision block for hidden nodes
    V_xy: np.ndarray   # n×m: cross-precision block
    y:    np.ndarray   # m-vector of observations


    def true_posterior_mean(self) -> np.ndarray:
        """μ = −V_xx⁻¹ V_xy y  (paper eq. 1)."""
        result: np.ndarray = -np.linalg.solve(self.V_xx, self.V_xy @ self.y)
        return result

    def true_posterior_cov(self) -> np.ndarray:
        """C_x|y = V_xx⁻¹  (paper eq. after eq. 1)."""
        return np.linalg.inv(self.V_xx)


# ── Loopy belief propagation for Gaussians ─────────────────────────────────────
# Paper §1: in the Gaussian case, BP messages are Gaussian, parameterised by
# mean and precision.  Each iteration, node xᵢ sends to neighbour xⱼ:
#   m_{i→j}(xⱼ) ∝ exp(−½ J_{ij} xⱼ²  + h_{ij} xⱼ)
# where J_{ij} and h_{ij} evolve through the message-passing schedule.
# "Parallel" (synchronous) updates: all messages updated simultaneously.

@dataclass
class GaussianMessage:
    """
    A scalar Gaussian message from node i to node j (paper §1 analysis).
    Parameterised in information (natural) form: message ∝ exp(h·x − ½J·x²).
    """
    precision: float   # J_{ij} — information precision contributed by this message
    info:      float   # h_{ij} — information mean contributed by this message

    def to_moment_form(self) -> tuple[float, float]:
        """Convert (J, h) → (mean, variance) = (h/J, 1/J)."""
        if self.precision == 0.0:
            return (0.0, float("inf"))
        return (self.info / self.precision, 1.0 / self.precision)


# ── Unwrapped tree analysis ───────────────────────────────────────────────────
# Paper §1 (main technique): loopy BP on graph G is equivalent to running exact BP
# on the "unwrapped tree" T_∞ of G.  The unwrapped tree replicates G while
# preserving local connectivity but eliminating loops.
# Key structural result (paper eq. 2):
#   μ̃(1) = μ(1) + C̃_{x₁|y} · e
# where μ̃ is the loopy belief mean, μ is the true posterior mean, and e is
# a vector that is zero except at leaf nodes of the unwrapped tree.
# As the tree grows deeper (more iterations), the leaf-node contributions decay
# if the conditional correlations between root and leaves → 0.

@dataclass
class UnwrappedTree:
    """
    Conceptual representation of the unwrapped tree for t iterations of loopy BP.
    The unwrapped tree has the same local connectivity as the loopy graph;
    nodes are replicated to break cycles.  After t iterations, the belief at
    the root of T_t equals the belief at the corresponding node in the loopy graph
    after t iterations.
    """
    loopy_n_nodes:   int     # number of nodes in the original loopy graph
    n_iterations:    int     # t: corresponds to depth of the unwrapped tree
    # Number of leaf nodes grows exponentially with depth for general graphs


# ── Main results ──────────────────────────────────────────────────────────────
# Paper main results (from abstract and §1):
# (1) When BP converges, it gives the correct posterior MEANS for all topologies.
# (2) The posterior VARIANCES are generally incorrect (underestimates — overconfident).
# (3) The error in means and variances is bounded by the conditional correlation
#     between root and leaf nodes of the unwrapped tree (paper eq. 2-3).
# (4) Sufficient condition for convergence: the conditional correlations decay to 0.
# (5) max-product BP at convergence finds at least local MAP estimates (non-Gaussian too).

def loopy_bp_mean_error(
    true_mean:     np.ndarray,    # μ: true posterior means
    loopy_mean:    np.ndarray,    # μ̃: loopy BP beliefs at convergence
    leaf_corr:     np.ndarray,    # C̃_{x₁|y} e: leaf correlation term (paper eq. 2)
) -> np.ndarray:
    """
    Exact error formula (paper eq. 2): μ̃(1) − μ(1) = C̃_{x₁|y} e.
    At convergence the error is determined by leaf-node conditional correlations.
    If leaf correlations → 0 (fast convergence), the means become exact.
    """
    err: np.ndarray = loopy_mean - true_mean   # should equal leaf_corr when paper's eq. 2 holds
    return err


def variance_underestimate(
    true_var:   float,    # σ²(i): true marginal posterior variance at node i
    loopy_var:  float,    # σ̃²(i): loopy BP variance estimate
) -> float:
    """
    Paper eq. 3: loopy variance is generally less than the true variance
    when the conditional correlation between root and other replicas is positive.
    Returns the underestimate amount: true_var − loopy_var ≥ 0.
    """
    return true_var - loopy_var


# ── Convergence condition ─────────────────────────────────────────────────────
# Paper: a sufficient condition for convergence is that the spectral radius of
# the matrix R (related to the message-passing update equations) is < 1.
# For Gaussian models, R can be expressed in terms of the precision matrix V.
# Rapid decay of C̃_{x₁|y} e both guarantees convergence and bounds the mean error.

def spectral_convergence_check(update_matrix: np.ndarray) -> bool:
    """
    Check whether loopy BP will converge: spectral radius of update matrix < 1.
    update_matrix encodes the linear update rule for message precisions.
    """
    rho = float(np.max(np.abs(np.linalg.eigvals(update_matrix))))
    return rho < 1.0


# ── Max-product algorithm ─────────────────────────────────────────────────────
# Paper §2: max-product BP replaces sum-product messages with max-product messages.
# On trees, max-product finds the globally optimal MAP assignment.
# On loopy graphs (non-Gaussian too), the paper shows:
#   Convergence points of max-product are at least local maxima of P(x|y).
# This motivates using max-product in loopy networks for approximate MAP inference.

def max_product_message(
    self_info:        float,   # local observation precision for node i
    neighbour_prec:   float,   # precision contributed by each neighbour
    n_neighbours:     int,     # number of neighbours of i
) -> float:
    """
    Scalar Gaussian max-product message precision update (simplified).
    In the Gaussian case, sum-product and max-product have the same fixed points.
    Max-product converges to the same beliefs as sum-product when both converge.
    """
    # effective precision excluding one neighbour (the recipient of the message)
    return self_info + (n_neighbours - 1) * neighbour_prec


# ── Turbo code connection ──────────────────────────────────────────────────────
# Paper §1: the dramatic near-Shannon-limit performance of Turbo codes (Berrou et al.)
# was later shown to result from running loopy BP on the code's factor graph.
# This motivated the theoretical analysis in this paper.
# The code's trellis structure creates a graph with loops; yet the decoder converges
# and achieves excellent performance — the paper explains why.

@dataclass
class TurboCodeAnalogy:
    """
    Conceptual link between Turbo codes and loopy BP (paper §1).
    A Turbo code decoder iterates between two component BCJR (forward-backward)
    decoders, passing "extrinsic information" (messages) between them.
    This is equivalent to one iteration of loopy BP on the code's factor graph.
    """
    code_rate:           float   # e.g. 1/3 for a rate-1/3 Turbo code
    n_iterations:        int     # number of decoder iterations (loopy BP sweeps)
    bit_error_rate:      float   # empirically near Shannon limit


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_true_posterior_gaussian() -> None:
    # 2-hidden, 2-observed Gaussian model; compute exact posterior mean
    V_xx = np.array([[2.0, -0.5], [-0.5, 1.5]])
    V_xy = np.array([[1.0, 0.0], [0.0, 1.0]])
    y    = np.array([0.3, -0.1])
    model = GaussianGraphicalModel(V_xx=V_xx, V_xy=V_xy, y=y)
    mu    = model.true_posterior_mean()
    cov   = model.true_posterior_cov()
    assert mu.shape == (2,)
    assert cov.shape == (2, 2)
    # Covariance must be positive semi-definite
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals >= -1e-10)


def test_example_message_form_conversion() -> None:
    # Convert a Gaussian message from information to moment form
    msg = GaussianMessage(precision=2.0, info=1.0)
    mean, var = msg.to_moment_form()
    assert abs(mean - 0.5) < 1e-10   # h/J = 1/2
    assert abs(var  - 0.5) < 1e-10   # 1/J = 1/2


def test_example_variance_underestimate() -> None:
    # Loopy BP is overconfident (underestimates variance)
    true_var  = 1.2
    loopy_var = 0.8
    underest  = variance_underestimate(true_var, loopy_var)
    assert underest >= 0.0   # true variance ≥ loopy variance (paper §1)


def test_example_convergence_check() -> None:
    # A 2×2 update matrix with spectral radius < 1 → convergence
    R = np.array([[0.3, 0.1], [0.2, 0.4]])
    assert spectral_convergence_check(R)
    # Spectral radius > 1 → no convergence guarantee
    R_div = np.array([[1.5, 0.0], [0.0, 0.5]])
    assert not spectral_convergence_check(R_div)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full proof of eq. 2 and eq. 3 (paper §1 analysis) — the derivation
#            uses the relationship between loopy and unwrapped inverse covariance
#            matrices; mathematical argument, not illuminated by code
# uncovered: discrete-variable loopy BP — the paper focuses on Gaussians for
#            tractability; the behaviour of loopy BP for discrete variables is
#            more complex and requires separate analysis
# uncovered: LDPC codes as loopy BP — a parallel to Turbo codes; mentioned in the
#            paper's related work but not developed in detail here
# uncovered: sufficient conditions on the precision matrix structure for convergence —
#            the paper gives spectral conditions; checking these in general
#            requires computing the full eigensystem of a problem-size matrix
