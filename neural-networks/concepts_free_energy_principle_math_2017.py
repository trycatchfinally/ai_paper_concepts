"""
Buckley, Kim, McGregor & Seth (2017) — "The free energy principle for action and perception: A mathematical review"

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

# ── Sensory Surprisal ─────────────────────────────────────────────────────────

def sensory_surprisal(p_phi: float) -> float:
    # Paper §2: surprisal = -ln p(ϕ).  Large when p(ϕ) is small (atypical event).
    # Distinct from common-sense surprise; it is the information-theoretic
    # self-information of the sensory observation.
    if p_phi <= 0.0:
        return math.inf
    return -math.log(p_phi)


def test_certain_observation_zero_surprisal() -> None:
    assert sensory_surprisal(1.0) == 0.0


def test_rare_observation_high_surprisal() -> None:
    assert sensory_surprisal(0.001) > sensory_surprisal(0.5)


# ── Variational Free Energy (VFE) ─────────────────────────────────────────────

def variational_free_energy_kl_form(
    kl_q_posterior: float,
    neg_log_evidence: float,
) -> float:
    # Paper §3 Eq.(6,7): F = KL[q(ϑ) || p(ϑ|ϕ)] + (-ln p(ϕ))
    # VFE is always ≥ surprisal because KL ≥ 0.
    # Minimising F → q(ϑ) ≈ p(ϑ|ϕ) (approximate posterior).
    return kl_q_posterior + neg_log_evidence


def variational_free_energy_energy_entropy(
    average_energy: float,
    entropy_q: float,
) -> float:
    # Paper §3 Eq.(9): F = <E(ϑ,ϕ)>_q  −  H[q(ϑ)]
    # "Energy" ≡ -ln p(ϑ,ϕ); "entropy" of the recognition density q.
    # By analogy with Helmholtz thermodynamic free energy (Table 1).
    return average_energy - entropy_q


def test_vfe_upper_bounds_surprisal() -> None:
    # F ≥ -ln p(ϕ)  because KL ≥ 0
    kl = 0.4
    neg_log_ev = 1.2
    F = variational_free_energy_kl_form(kl, neg_log_ev)
    assert F >= neg_log_ev


def test_vfe_equals_surprisal_when_kl_zero() -> None:
    # Perfect posterior → KL = 0 → VFE = surprisal (tight bound)
    kl = 0.0
    neg_log_ev = 1.5
    F = variational_free_energy_kl_form(kl, neg_log_ev)
    assert F == neg_log_ev


# ── Laplace Approximation of the R-density ───────────────────────────────────

def laplace_encoded_energy(
    mu: float,          # mean of Gaussian R-density (brain state / sufficient statistic)
    phi: float,         # sensory observation
    g: Callable[[float], float],   # generative mapping g(µ; θ)
    mu_bar: float,      # prior mean on µ
    sigma_z: float,     # variance of observation noise
    sigma_w: float,     # variance of prior (state noise)
) -> float:
    # Paper §4 Eq.(18): Laplace-encoded energy E(µ, ϕ).
    # Under Gaussian R-density q(ϑ) ≈ N(ϑ; µ, ζ*), and Gaussian G-density,
    # the VFE simplifies to a sum of squared prediction errors weighted by precisions.
    obs_error = phi - g(mu)
    prior_error = mu - mu_bar
    # Each squared error is divided by 2*variance (= half the precision * error²)
    return (obs_error ** 2) / (2.0 * sigma_z) + (prior_error ** 2) / (2.0 * sigma_w)


def test_laplace_energy_zero_at_perfect_fit() -> None:
    g = lambda m: m  # identity mapping
    energy = laplace_encoded_energy(
        mu=3.0, phi=3.0,
        g=g,
        mu_bar=3.0,
        sigma_z=1.0,
        sigma_w=1.0,
    )
    assert energy == 0.0


def test_laplace_energy_positive_with_errors() -> None:
    g = lambda m: m
    energy = laplace_encoded_energy(
        mu=2.0, phi=5.0,
        g=g,
        mu_bar=0.0,
        sigma_z=1.0,
        sigma_w=1.0,
    )
    assert energy > 0.0


# ── Generative Model (G-density) ─────────────────────────────────────────────

def static_generative_model(
    mu: float,
    phi: float,
    g: Callable[[float], float],
    mu_bar: float,
    sigma_z: float,
    sigma_w: float,
) -> tuple[float, float]:
    # Paper §5.1: simplest G-density.
    # Likelihood: p(ϕ|µ) = N(ϕ; g(µ), σ_z)
    # Prior:      p(µ)   = N(µ; µ̄, σ_w)
    # Returns (log_likelihood, log_prior) — both negative (energy convention).
    obs_pred_error = phi - g(mu)
    log_likelihood = -(obs_pred_error ** 2) / (2.0 * sigma_z) - 0.5 * math.log(2 * math.pi * sigma_z)
    prior_error = mu - mu_bar
    log_prior = -(prior_error ** 2) / (2.0 * sigma_w) - 0.5 * math.log(2 * math.pi * sigma_w)
    return log_likelihood, log_prior


def test_log_likelihood_maximised_at_true_observation() -> None:
    g = lambda m: m
    ll1, _ = static_generative_model(mu=4.0, phi=4.0, g=g, mu_bar=0.0, sigma_z=1.0, sigma_w=1.0)
    ll2, _ = static_generative_model(mu=4.0, phi=8.0, g=g, mu_bar=0.0, sigma_z=1.0, sigma_w=1.0)
    assert ll1 > ll2   # better fit → higher log-likelihood


# ── VFE Minimisation by Gradient Descent (Perception) ────────────────────────

def vfe_gradient_wrt_mu(
    mu: float,
    phi: float,
    g: Callable[[float], float],
    g_prime: Callable[[float], float],  # dg/dµ
    mu_bar: float,
    sigma_z: float,
    sigma_w: float,
) -> float:
    # Paper §6: gradient descent on VFE wrt µ implements perceptual inference.
    # ∂F/∂µ = -(ϕ - g(µ)) * g′(µ) / σ_z  +  (µ - µ̄) / σ_w
    # The brain minimises VFE by updating µ̇ = -∂F/∂µ (ascending gradient of
    # negative free energy).
    obs_error = phi - g(mu)
    return -obs_error * g_prime(mu) / sigma_z + (mu - mu_bar) / sigma_w


def gradient_descent_step(
    mu: float,
    gradient: float,
    step_size: float = 0.01,
) -> float:
    # Paper §6: µ evolves toward the VFE minimum.
    return mu - step_size * gradient


def test_gradient_zero_at_vfe_minimum() -> None:
    g = lambda m: m
    g_prime = lambda m: 1.0
    # At µ = µ̄ = ϕ, both terms vanish
    grad = vfe_gradient_wrt_mu(
        mu=3.0, phi=3.0, g=g, g_prime=g_prime,
        mu_bar=3.0, sigma_z=1.0, sigma_w=1.0,
    )
    assert abs(grad) < 1e-12


def test_gradient_descent_reduces_vfe() -> None:
    g = lambda m: m
    g_prime = lambda m: 1.0
    mu0 = 0.0
    phi = 5.0
    mu_bar = 5.0
    for _ in range(200):
        grad = vfe_gradient_wrt_mu(mu0, phi, g, g_prime, mu_bar, 1.0, 1.0)
        mu0 = gradient_descent_step(mu0, grad, step_size=0.05)
    vfe_final = laplace_encoded_energy(mu0, phi, g, mu_bar, 1.0, 1.0)
    vfe_initial = laplace_encoded_energy(0.0, phi, g, mu_bar, 1.0, 1.0)
    assert vfe_final < vfe_initial


# ── Active Inference (Action) ─────────────────────────────────────────────────

def action_gradient(
    a: float,
    phi: float,
    g: Callable[[float], float],
    g_prime_action: Callable[[float], float],  # ∂g/∂a (via inverse model)
    mu: float,
    sigma_z: float,
) -> float:
    # Paper §7: action a is chosen by gradient descent on VFE wrt a.
    # Action changes sensory input ϕ → ϕ(a) to satisfy predictions.
    # Formally symmetric to perceptual inference (§2.3 "active inference").
    obs_error = phi - g(mu)
    # ∂F/∂a = -(ϕ - g(µ)) * ∂ϕ/∂a / σ_z  — action minimises prediction error
    # by actually changing the sensory signal through bodily movement.
    return -obs_error * g_prime_action(a) / sigma_z


def test_action_zero_when_prediction_met() -> None:
    g = lambda m: m
    g_prime_a = lambda a: 1.0
    # Observation equals prediction → no action needed
    grad = action_gradient(
        a=0.0, phi=3.0, g=g, g_prime_action=g_prime_a,
        mu=3.0, sigma_z=1.0,
    )
    assert abs(grad) < 1e-12


# ── Dynamical Generative Model (Generalised Coordinates) ─────────────────────

def generalised_vfe(
    mu: float,
    mu_prime: float,   # ṁ (first generalised motion of the mean)
    phi: float,
    phi_prime: float,  # ϕ′ (first generalised motion of sensory data)
    g: Callable[[float], float],
    f: Callable[[float], float],   # equation of motion f(µ)
    sigma_z: float,
    sigma_w: float,
) -> float:
    # Paper §5.2 / Table 3: dynamical generative model.
    # G-density for dynamic model: p(ϕ̃, µ̃) = ∏_n p(ϕ[n]|µ[n]) p(µ[n+1]|µ[n])
    # VFE decomposes into prediction errors at each order of generalised motion.
    obs_error = phi - g(mu)
    motion_error = mu_prime - f(mu)
    obs_error_prime = phi_prime - (g(mu) * mu_prime)  # chain-rule approximation
    return (
        (obs_error ** 2) / (2.0 * sigma_z)
        + (motion_error ** 2) / (2.0 * sigma_w)
        + (obs_error_prime ** 2) / (2.0 * sigma_z)
    )


def test_generalised_vfe_zero_at_exact_trajectory() -> None:
    g = lambda m: m
    f = lambda m: 0.0   # fixed point dynamics
    vfe = generalised_vfe(
        mu=2.0, mu_prime=0.0,
        phi=2.0, phi_prime=0.0,
        g=g, f=f,
        sigma_z=1.0, sigma_w=1.0,
    )
    assert abs(vfe) < 1e-10


# ── Bayesian Thermostat (Appendix B) ─────────────────────────────────────────

def thermostat_vfe(
    mu_temp: float,     # agent's belief about temperature
    phi_temp: float,    # sensed temperature
    desired_temp: float,
    sigma_z: float = 1.0,
    sigma_w: float = 1.0,
) -> float:
    # Paper Appendix B: illustrative agent-based model (dynamic Bayesian thermostat).
    # The agent minimises VFE by acting to bring temperature toward desired_temp
    # (encoded as prior µ̄ = desired_temp) and by updating beliefs about temperature.
    g = lambda m: m  # identity generative mapping
    return laplace_encoded_energy(mu_temp, phi_temp, g, desired_temp, sigma_z, sigma_w)


def thermostat_action(
    mu_temp: float,
    desired_temp: float,
    action_gain: float = 1.0,
) -> float:
    # Paper §7, Appendix B: action proportional to deviation from prior preference.
    # Heating/cooling drives sensory input toward the prior expectation.
    return action_gain * (desired_temp - mu_temp)


def test_thermostat_no_action_at_setpoint() -> None:
    assert thermostat_action(20.0, 20.0) == 0.0


def test_thermostat_acts_to_restore_setpoint() -> None:
    # Current temperature 15°C, setpoint 20°C → positive (heating) action
    a = thermostat_action(15.0, 20.0)
    assert a > 0.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: hierarchical generative model with empirical priors (§8) — requires
#   multi-level numerical simulation; too complex for stdlib+numpy
# uncovered: full recognition dynamics / neuronal activity equations (§8.3) —
#   needs the complete DEM machinery
# uncovered: synaptic efficacy and gain (parameters/hyperparameters §8.4) —
#   requires parameterised SPM/DEM-style optimisation loops
# uncovered: ensemble learning (Appendix A) — variational Bayes with
#   mean-field factorisation; tractable but would duplicate §3 without added insight
