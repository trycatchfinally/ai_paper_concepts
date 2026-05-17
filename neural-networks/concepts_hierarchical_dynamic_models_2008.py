"""
Friston (2008) — "Hierarchical Models in the Brain"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from typing import Callable
import numpy as np

# ── Generalised Coordinates of Motion ────────────────────────────────────────

def generalised_state(x: float, x_dot: float, x_ddot: float) -> np.ndarray:
    # Paper §"Notation": x̃ := [x, x′, x″, …]^T encodes a trajectory
    # (position, velocity, acceleration…) rather than a single point.
    return np.array([x, x_dot, x_ddot])


def shift_operator_D(order: int) -> np.ndarray:
    # Paper §"Generalised state-space models": block-matrix derivative operator D.
    # D shifts x̃ so x[i] is replaced by x[i+1], implementing ẋ̃ = Dx̃ in free motion.
    D = np.zeros((order, order))
    for i in range(order - 1):
        D[i, i + 1] = 1.0
    return D


def test_shift_operator_structure() -> None:
    D = shift_operator_D(3)
    # D applied to [x, x′, x″] yields [x′, x″, 0]
    x_tilde = np.array([1.0, 2.0, 3.0])
    result = D @ x_tilde
    assert result[0] == 2.0
    assert result[1] == 3.0
    assert result[2] == 0.0


# ── Temporal Precision (Autocorrelation Structure) ────────────────────────────

def temporal_precision_matrix(order: int, roughness: float) -> np.ndarray:
    # Paper §"The precisions and temporal smoothness" Eq.(9):
    # S(c)^{-1} encodes autocorrelation with roughness parameter c (precision of
    # Gaussian autocorrelation).  Higher c → smoother fluctuations → faster falloff
    # of precision over derivative orders.
    # Here we build the inverse (precision) directly for order=3 as an illustration.
    inv = np.zeros((order, order))
    if order >= 1:
        inv[0, 0] = 1.0
    if order >= 2:
        inv[0, 2] = -0.5 * roughness  # off-diagonal coupling
        inv[2, 0] = -0.5 * roughness
        inv[1, 1] = 0.5 * roughness
    if order >= 3:
        inv[2, 2] = 0.75 * roughness ** 2
    return inv


def test_temporal_precision_diagonal_positive() -> None:
    P = temporal_precision_matrix(3, roughness=4.0)
    # Diagonal elements should be positive (encoding non-trivial precision)
    assert P[0, 0] > 0.0
    assert P[1, 1] > 0.0
    assert P[2, 2] > 0.0


# ── Gaussian Energy Function (log-joint) ─────────────────────────────────────

def prediction_error_energy(
    e_tilde: np.ndarray,
    precision: np.ndarray,
) -> float:
    # Paper §"Energy functions" Eq.(10):
    # -ln p(ỹ, x̃|h, λ) ∝ ½ ẽ^T P̃ ẽ — a quadratic form in prediction errors.
    # e_tilde: stacked prediction errors for response and motion of hidden states.
    # precision: P̃ block-precision matrix.
    return float(0.5 * e_tilde @ precision @ e_tilde)


def response_prediction_error(
    y_tilde: np.ndarray,
    g_tilde: np.ndarray,
) -> np.ndarray:
    # Paper §"Energy functions" Eq.(10): ẽ_z = ỹ − g̃  (observation prediction error)
    return y_tilde - g_tilde  # type: ignore[no-any-return]


def state_prediction_error(
    Dx_tilde: np.ndarray,
    f_tilde: np.ndarray,
) -> np.ndarray:
    # Paper §"Energy functions" Eq.(10): ẽ_w = Dx̃ − f̃  (motion prediction error)
    return Dx_tilde - f_tilde  # type: ignore[no-any-return]


def test_zero_prediction_error_gives_zero_energy() -> None:
    P = np.eye(3)
    e = np.zeros(3)
    assert prediction_error_energy(e, P) == 0.0


def test_nonzero_prediction_error_gives_positive_energy() -> None:
    P = np.eye(3)
    e = np.array([1.0, 0.0, 0.0])
    assert prediction_error_energy(e, P) == 0.5


# ── Hierarchical Dynamic Model (HDM) Structure ───────────────────────────────

def hdm_level_prediction_error(
    v_lower: np.ndarray,          # causes output at level i-1
    g_func: Callable[[np.ndarray, np.ndarray], np.ndarray],  # g^(i)
    x_upper: np.ndarray,          # hidden states at level i
    v_upper: np.ndarray,          # causes at level i
) -> np.ndarray:
    # Paper §"Hierarchical forms" Eq.(6,11): prediction error on causes at level i.
    # e^(i)_v = v^(i-1) − g(x^(i), v^(i))
    # Higher-level prediction g^(i+1) acts as empirical prior on v^(i).
    return v_lower - g_func(x_upper, v_upper)  # type: ignore[no-any-return]


def test_hdm_level_prediction_error_zero_when_matched() -> None:
    v_lower = np.array([2.0, 3.0])
    def g_identity(x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return v
    error = hdm_level_prediction_error(
        v_lower, g_identity,
        x_upper=np.zeros(2), v_upper=v_lower
    )
    assert np.allclose(error, 0.0)


# ── Variational Free Energy (Lower Bound on Log-Evidence) ────────────────────

def variational_free_energy(
    internal_energy: float,
    entropy_q: float,
) -> float:
    # Paper §"Model Inversion" Eq.(15):
    # F = <U>_q − H[q]  =  -ELBO  (energies defined with sign from physics convention
    # where F increases with log-evidence per paper §"Energy functions").
    # internal_energy = -<ln p(ỹ, W)>_q
    # entropy_q = H[q(W)]  (positive quantity)
    return internal_energy - entropy_q


def free_energy_as_kl_plus_neglogev(
    kl_divergence: float,
    neg_log_evidence: float,
) -> float:
    # Paper §"Model Inversion" Eq.(15): F = D[q||p] + (-ln p(ỹ|m))
    # Minimising F tightens this bound on the log-evidence.
    return kl_divergence + neg_log_evidence


def test_free_energy_bound() -> None:
    # F ≥ -ln p(ỹ|m) because KL ≥ 0
    kl = 0.3
    neg_log_ev = 1.5
    F = free_energy_as_kl_plus_neglogev(kl, neg_log_ev)
    assert F >= neg_log_ev


# ── Dynamic Expectation Maximisation (DEM) ───────────────────────────────────

def d_step_gradient(
    variational_energy_grad: np.ndarray,
    D: np.ndarray,
    mu_tilde: np.ndarray,
) -> np.ndarray:
    # Paper §"The D-step": conditional mode update for time-varying states.
    # μ̃̇ = D μ̃ + κ · ∇_μ̃ V(t)
    # In continuous time the mode must satisfy both the gradient ascent and
    # the constraint that the path of the mode IS the mode of the path.
    kappa = 1.0  # learning rate / gradient step
    return D @ mu_tilde + kappa * variational_energy_grad  # type: ignore[no-any-return]


def e_step_update(
    time_integral_grad: np.ndarray,
    prior_energy_grad: np.ndarray,
) -> np.ndarray:
    # Paper §"Dynamic Expectation Maximisation": E-step updates parameter mode.
    # V̄^h = ∫ <U(t)>_{q(u)q(λ)} dt + U^h  (accumulated over all observations)
    return time_integral_grad + prior_energy_grad  # type: ignore[no-any-return]


def m_step_update(
    time_integral_grad: np.ndarray,
    prior_energy_grad: np.ndarray,
) -> np.ndarray:
    # Paper §"Dynamic Expectation Maximisation": M-step updates hyperparameter mode.
    # Hyperparameters λ control amplitude and smoothness of random fluctuations.
    return time_integral_grad + prior_energy_grad  # type: ignore[no-any-return]


def test_d_step_zero_gradient_gives_free_motion() -> None:
    D = shift_operator_D(3)
    mu = np.array([1.0, 2.0, 3.0])
    grad = np.zeros(3)
    result = d_step_gradient(grad, D, mu)
    # With zero gradient, update is pure free motion under D
    expected = D @ mu
    assert np.allclose(result, expected)


# ── Mean-Field Approximation ──────────────────────────────────────────────────

def mean_field_partition(
    u_mean: np.ndarray,
    h_mean: np.ndarray,
    l_mean: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Paper §"Model Inversion": q(W) = q(u(t)) q(h) q(λ)
    # States (u), parameters (h/θ), hyperparameters (λ) treated as conditionally
    # independent — the mean-field or ensemble-learning factorisation.
    return u_mean, h_mean, l_mean


def test_mean_field_partition_returns_same_arrays() -> None:
    u = np.array([1.0])
    h = np.array([2.0])
    l = np.array([3.0])
    ru, rh, rl = mean_field_partition(u, h, l)
    assert np.allclose(ru, u)
    assert np.allclose(rh, h)
    assert np.allclose(rl, l)


# ── Neural Network Interpretation ────────────────────────────────────────────

def prediction_error_propagation(
    e_v: np.ndarray,       # prediction error on causes (upward message)
    precision: np.ndarray, # P̃ — precision weighting
    g_jacobian: np.ndarray,# ∂g/∂v — forward connection weights
) -> np.ndarray:
    # Paper §"Neural implementation": forward connections carry precision-weighted
    # prediction errors upward; backward connections carry predictions downward.
    # Neurons encoding prediction errors (superficial pyramidal cells) respond to
    # the discrepancy between top-down prediction and bottom-up input.
    return precision @ e_v  # type: ignore[no-any-return]


def backward_prediction(
    mu_upper: np.ndarray,  # expected cause at level i+1
    g_func: Callable[[np.ndarray], np.ndarray],  # generative mapping
) -> np.ndarray:
    # Paper §"Neural implementation": backward (descending) connections carry
    # the prediction g̃(x̃^(i+1), ṽ^(i+1)) to level i as a prior mean.
    return g_func(mu_upper)


def test_neural_prediction_error_shape_preserved() -> None:
    e_v = np.array([0.5, -0.3])
    P = np.eye(2)
    g_jac = np.eye(2)
    out = prediction_error_propagation(e_v, P, g_jac)
    assert out.shape == e_v.shape


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: DEM worked examples (DCM, blind deconvolution, ICA) — require
#   full numerical simulation with SPM-style toolbox; too complex for stdlib+numpy
# uncovered: conditional covariance / precision derivation (Eq.20) — closed-form
#   solution involves Hessian of the log-joint; math beyond stdlib+numpy scope
# uncovered: generalised filtering vs Kalman filtering comparison — needs
#   continuous-time Riccati ODE integration
# uncovered: evoked response simulation — requires specific biophysical parameters
#   from DCM literature
