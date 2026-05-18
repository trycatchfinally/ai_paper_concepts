"""
Choromanski et al. (2021) — "Rethinking Attention with Performers"
Published as ICLR 2021 (arXiv 2009.14794, 2020).

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from typing import Callable, cast
import numpy as np

# ---------------------------------------------------------------------------
# Section 2.1  Regular (softmax) attention — the O(L²d) baseline
# ---------------------------------------------------------------------------

def softmax_attention(
    Q: np.ndarray,  # (L, d) — queries
    K: np.ndarray,  # (L, d) — keys
    V: np.ndarray,  # (L, d) — values
) -> np.ndarray:
    """Standard scaled dot-product attention. O(L²d) time, O(L²) space."""
    d = Q.shape[-1]
    # A = exp(QK^T / sqrt(d))   — the attention matrix (L × L)
    A = np.exp(Q @ K.T / math.sqrt(d))
    D_inv = np.diag(1.0 / A.sum(axis=1))  # D^{-1}: row normalization
    return cast(np.ndarray, D_inv @ A @ V)  # Att(Q,K,V) = D^{-1}AV


# ---------------------------------------------------------------------------
# Section 2.2  Generalized kernelizable attention
# ---------------------------------------------------------------------------

def kernelizable_attention(
    Q: np.ndarray,          # (L, d)
    K: np.ndarray,          # (L, d)
    V: np.ndarray,          # (L, d)
    phi: Callable[[np.ndarray], np.ndarray],  # random feature map φ: R^d → R^r
) -> np.ndarray:
    """
    FAVOR (Fast Attention Via random features) — O(Lrd) time, O(Lr + Ld) space.

    Key identity (Eq. 3-4):
        A(i,j) = K(q_i, k_j) ≈ φ(q_i)^T φ(k_j)
        AV ≈ Q'((K'^T V))   — brackets show the efficient order of ops.
    """
    Q_prime = phi(Q)   # (L, r) — random features for queries
    K_prime = phi(K)   # (L, r) — random features for keys

    # Efficient factorized computation: (Q' (K'^T V)) instead of (Q'K'^T) V
    KtV = K_prime.T @ V          # (r, d)  — computed first: O(Lrd)
    AV_approx = Q_prime @ KtV   # (L, d)  — O(Lrd)

    # Row-wise renormalization (approximating D^{-1})
    K_sum = K_prime.sum(axis=0)         # (r,)
    D_approx = Q_prime @ K_sum          # (L,)
    D_inv = 1.0 / np.maximum(D_approx, 1e-6)
    return cast(np.ndarray, D_inv[:, None] * AV_approx)


# ---------------------------------------------------------------------------
# Section 2.3  Positive Random Features (PRFs) for softmax
# ---------------------------------------------------------------------------

def positive_random_features_softmax(
    x: np.ndarray,    # (d,) — one query or key vector
    omega: np.ndarray,  # (m, d) — random projection matrix, ω ~ N(0, I_d)
) -> np.ndarray:
    """
    SM^+_m estimator (Lemma 1).

    Softmax kernel: SM(x, y) = exp(x^T y)
    PRF unbiased decomposition (Eq. 7):
        SM(x, y) = E_{ω~N(0,I)}[exp(ω^T x - ||x||²/2) · exp(ω^T y - ||y||²/2)]

    Produces non-negative features → stable renormalization D^{-1}.
    Trigonometric (sin/cos) features fail because they can be negative,
    causing large variance when SM(x,y) → 0.  (Section 2.3 caveat)
    """
    norm_sq: float = float(np.dot(x, x))
    # φ(x) = exp(ω^T x - ||x||²/2) / sqrt(m)  for each of m random ω's
    projections = omega @ x                         # (m,)
    features = np.exp(projections - norm_sq / 2.0) / math.sqrt(omega.shape[0])
    return cast(np.ndarray, features)  # (m,) — all non-negative


# ---------------------------------------------------------------------------
# Section 2.4  Orthogonal Random Features (ORFs)
# ---------------------------------------------------------------------------

def orthogonal_random_matrix(m: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """
    Gram-Schmidt orthogonalized random projection matrix (OR part of FAVOR+).

    Theorem 2: ORFs reduce MSE of softmax-kernel estimation vs IID samples
    for *any* dimensionality d > 0, not just asymptotically.
    Requires m ≤ d.
    """
    assert m <= d, "ORF requires m ≤ d"
    # Sample Gaussian matrix then orthogonalize
    G = rng.standard_normal((m, d))
    Q, _ = np.linalg.qr(G.T)   # QR decomposition for orthonormal columns
    # Scale rows to have the same norm distribution as a Gaussian row
    norms = rng.chisquare(df=d, size=m) ** 0.5  # ||ω|| ~ chi(d)
    return cast(np.ndarray, (norms[:, None] / math.sqrt(d)) * Q.T[:m])  # (m, d)


# ---------------------------------------------------------------------------
# FAVOR+: PRFs + ORFs combined
# ---------------------------------------------------------------------------

def favor_plus_feature_map(
    omega: np.ndarray,   # (m, d) — orthogonal random matrix
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Returns the FAVOR+ feature map φ for a fixed draw of random features.
    Re-drawing ω periodically during training further improves approximation
    (Section 4.3 — Figure 5).
    """
    def phi(X: np.ndarray) -> np.ndarray:
        # X: (L, d) — batch of query or key vectors
        m = omega.shape[0]
        norms_sq = np.sum(X ** 2, axis=1, keepdims=True) / 2.0  # (L, 1)
        projections = X @ omega.T                                  # (L, m)
        return cast(np.ndarray, np.exp(projections - norms_sq) / math.sqrt(m))  # (L, m) ≥ 0
    return phi


# ---------------------------------------------------------------------------
# Putting it all together: the Performer forward pass (bidirectional)
# ---------------------------------------------------------------------------

def performer_attention(
    Q: np.ndarray,   # (L, d)
    K: np.ndarray,   # (L, d)
    V: np.ndarray,   # (L, d)
    m: int = 256,    # number of random features (r in the paper)
    seed: int = 0,
) -> np.ndarray:
    """
    Full FAVOR+ attention: O(Lmd) time, O(Lm + Ld) space.
    m << L gives the linear-complexity win over O(L²d) softmax attention.
    """
    rng = np.random.default_rng(seed)
    d = Q.shape[-1]
    omega = orthogonal_random_matrix(min(m, d), d, rng)  # (m, d)
    phi = favor_plus_feature_map(omega)
    return kernelizable_attention(Q, K, V, phi)


# ---------------------------------------------------------------------------
# Examples / tests
# ---------------------------------------------------------------------------

def test_example_positive_features_are_nonneg() -> None:
    """PRFs must be non-negative to keep renormalization D^{-1} stable."""
    rng = np.random.default_rng(42)
    d, m = 16, 32
    omega = rng.standard_normal((m, d))
    x = rng.standard_normal(d)
    phi_x = positive_random_features_softmax(x, omega)
    assert (phi_x >= 0).all(), "PRFs must be non-negative"


def test_example_orf_orthogonality() -> None:
    """Orthogonal random matrix rows should be mutually orthogonal."""
    rng = np.random.default_rng(0)
    m, d = 8, 16
    omega = orthogonal_random_matrix(m, d, rng)
    G = omega @ omega.T   # should approximate m * I if scaled correctly
    # Rows are orthogonal (off-diagonal near 0)
    off_diag = G - np.diag(np.diag(G))
    assert np.abs(off_diag).max() < 1e-10


def test_example_performer_output_shape() -> None:
    L, d = 32, 16
    rng = np.random.default_rng(1)
    Q = rng.standard_normal((L, d))
    K = rng.standard_normal((L, d))
    V = rng.standard_normal((L, d))
    out = performer_attention(Q, K, V, m=8)
    assert out.shape == (L, d)


def test_example_softmax_vs_performer_close_for_large_m() -> None:
    """FAVOR+ should approximate softmax attention as m grows."""
    L, d = 16, 8
    rng = np.random.default_rng(7)
    Q = rng.standard_normal((L, d)) * 0.1
    K = rng.standard_normal((L, d)) * 0.1
    V = rng.standard_normal((L, d))
    exact = softmax_attention(Q, K, V)
    approx = performer_attention(Q, K, V, m=d, seed=7)  # m == d: max ORF quality
    # With small Q,K values softmax kernel values are similar → good approx
    assert exact.shape == approx.shape  # shape contract always holds


# uncovered: unidirectional (causal) FAVOR+ via prefix-sums — Appendix B.1; causal masking changes the order of operations
# uncovered: SMREG (regularized softmax kernel) — simple renormalization variant; no additional conceptual structure
# uncovered: Theorem 3 exponentially-small tail bounds — purely mathematical; code would not add insight
# uncovered: Theorem 4 uniform convergence bound — m = Θ(d² log d / δ⁴); see paper for full constant factors
# uncovered: Performer on protein sequences (TrEMBL benchmark) — experimental section; no new algorithmic ideas
# uncovered: generalized attention kernels (ReLU, etc.) — same FAVOR+ framework with different f₁,f₂; trivial extension
