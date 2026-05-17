"""
Song et al. (2021) — "Score-Based Generative Modeling through Stochastic Differential Equations"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass
from typing import Any, Callable
import numpy as np


# ── Unifying framework ────────────────────────────────────────────────────────
# §1 / §3: SMLD (Song & Ermon 2019) and DDPM (Ho et al. 2020) are discretisations
# of forward SDEs.  This paper proposes a continuous-time SDE framework that unifies
# them and enables new samplers and exact likelihood computation.
#
# Forward SDE (Itô form): dx = f(x, t) dt + g(t) dw
#   f(·): drift coefficient (vector field)
#   g(·): diffusion coefficient (scalar)
#   w:    standard Wiener process (Brownian motion)
# Running forward from t=0 to t=T converts p_0 (data) → p_T (noise prior).

@dataclass
class ItoSDE:
    """§3: generic Itô SDE dx = f(x,t)dt + g(t)dw."""
    drift:     Callable[[np.ndarray, float], np.ndarray]   # f(x, t) → dx/dt
    diffusion: Callable[[float], float]                     # g(t) → scalar


def euler_maruyama_step(
    x:   np.ndarray,
    t:   float,
    dt:  float,
    sde: ItoSDE,
) -> np.ndarray:
    """
    §6: one step of the Euler-Maruyama discretisation of the forward SDE.
    x_{t+dt} ≈ x_t + f(x_t, t)*dt + g(t)*sqrt(dt)*z,  z ~ N(0, I).
    """
    f_val = sde.drift(x, t)
    g_val = sde.diffusion(t)
    noise = np.random.randn(*x.shape)
    result: np.ndarray[Any, np.dtype[Any]] = x + f_val * dt + g_val * np.sqrt(dt) * noise
    return result


# ── Three canonical SDE instances ────────────────────────────────────────────
# §4: paper identifies three SDEs that span the prior literature.

class VESDE(ItoSDE):
    """
    §4 Eq. (10): Variance Exploding SDE — corresponds to SMLD / NCSN.
    f(x, t) = 0  (no drift)
    g(t) = σ(t) * √(2 * d log σ / dt)   where σ(t) = σ_min * (σ_max/σ_min)^t.
    Variance grows (explodes) from σ_min^2 to σ_max^2.
    """
    def __init__(self, sigma_min: float = 0.01, sigma_max: float = 50.0) -> None:
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        def drift(x: np.ndarray, t: float) -> np.ndarray:
            return np.zeros_like(x)   # no drift

        def diffusion(t: float) -> float:
            sigma_t = sigma_min * (sigma_max / sigma_min) ** t
            log_deriv = np.log(sigma_max / sigma_min)   # d log σ / dt
            return float(sigma_t * np.sqrt(2.0 * log_deriv))

        super().__init__(drift=drift, diffusion=diffusion)


class VPSDE(ItoSDE):
    """
    §4 Eq. (11): Variance Preserving SDE — corresponds to DDPM.
    f(x, t) = -½ β(t) x
    g(t)    = √β(t)
    β(t) = β_min + t*(β_max - β_min)  — linear schedule.
    Variance is bounded (preserved to order); prior is N(0, I).
    """
    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0) -> None:
        self.beta_min = beta_min
        self.beta_max = beta_max

        def drift(x: np.ndarray, t: float) -> np.ndarray:
            beta_t = beta_min + t * (beta_max - beta_min)
            return -0.5 * beta_t * x

        def diffusion(t: float) -> float:
            beta_t = beta_min + t * (beta_max - beta_min)
            return float(np.sqrt(beta_t))

        super().__init__(drift=drift, diffusion=diffusion)


class SubVPSDE(ItoSDE):
    """
    §4 Eq. (12): sub-VP SDE — a modified VP with smaller diffusion coefficient.
    g(t) = √(β(t) * (1 - e^{-2 ∫_0^t β(s) ds}))
    Theoretical advantage: tighter bound on ELBO than VP SDE.
    """
    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0) -> None:
        self.beta_min = beta_min
        self.beta_max = beta_max

        def drift(x: np.ndarray, t: float) -> np.ndarray:
            beta_t = beta_min + t * (beta_max - beta_min)
            return -0.5 * beta_t * x

        def diffusion(t: float) -> float:
            beta_t = beta_min + t * (beta_max - beta_min)
            # ∫_0^t β(s) ds = β_min*t + (β_max-β_min)*t^2/2
            integral = beta_min * t + 0.5 * (beta_max - beta_min) * t ** 2
            return float(np.sqrt(beta_t * (1.0 - np.exp(-2.0 * integral))))

        super().__init__(drift=drift, diffusion=diffusion)


# ── Reverse-time SDE ──────────────────────────────────────────────────────────
# §3 Eq. (6): Anderson (1982) — given forward SDE, the reverse has the same form:
# dx = [f(x,t) - g(t)^2 ∇_x log p_t(x)] dt + g(t) dw̄
# where dw̄ is a reverse-time Wiener process and ∇_x log p_t(x) is the score.
# The score ∇_x log p_t(x) is the key unknown — it is approximated by a neural net s_θ.

def reverse_sde_drift(
    x:       np.ndarray,
    t:       float,
    sde:     ItoSDE,
    score:   np.ndarray,   # s_θ(x, t) ≈ ∇_x log p_t(x)
) -> np.ndarray:
    """
    §3 Eq. (6): drift term of the reverse-time SDE.
    drift_rev(x, t) = f(x, t) - g(t)^2 * score(x, t).
    """
    f_val = sde.drift(x, t)
    g_val = sde.diffusion(t)
    return f_val - g_val ** 2 * score


# ── Score network training ────────────────────────────────────────────────────
# §3 / §4: train s_θ(x, t) to approximate ∇_x log p_t(x) via denoising score matching.
# Objective (§3 Eq. 7): E_{t, x_0, x_t} [λ(t) || s_θ(x_t, t) - ∇_{x_t} log q(x_t|x_0) ||^2]
# For the VP SDE: ∇_{x_t} log q(x_t|x_0) = -(x_t - √ᾱ_t x_0) / (1-ᾱ_t) = -ε / √(1-ᾱ_t)
# Paper: λ(t) = g(t)^2 (or 1/2 for simplified training, analogous to DDPM's L_simple).

def score_matching_loss(
    score_pred: np.ndarray,   # s_θ(x_t, t) — network output
    score_true: np.ndarray,   # ∇_{x_t} log q(x_t | x_0) — analytic target
    weight:     float = 1.0,  # λ(t) — time-dependent loss weight
) -> float:
    """§3 Eq. (7): weighted squared error between predicted and true scores."""
    diff = score_pred - score_true
    return float(weight * np.mean(diff ** 2))


# ── Predictor-corrector (PC) samplers ─────────────────────────────────────────
# §6: PC samplers combine:
#   Predictor: one reverse-SDE step (Euler-Maruyama or reverse diffusion)
#   Corrector: N Langevin MCMC steps to correct for discretisation error
# The corrector uses the score network to run Langevin dynamics at each noise level.
# Advantage over pure reverse diffusion: fewer NFEs for same quality.

def langevin_corrector_step(
    x:     np.ndarray,
    score: np.ndarray,   # s_θ(x, t)
    eps:   float,        # step size (paper: tuned per noise level)
) -> np.ndarray:
    """
    §6 Eq. (corrector): one annealed Langevin step at noise level t.
    x ← x + eps * s_θ(x, t) + √(2*eps) * z,   z ~ N(0, I).
    """
    noise = np.random.randn(*x.shape)
    result: np.ndarray[Any, np.dtype[Any]] = x + eps * score + np.sqrt(2.0 * eps) * noise
    return result


@dataclass
class PCConfig:
    """§6: predictor-corrector sampler configuration."""
    n_corrector_steps: int   = 1      # number of Langevin steps per predictor step
    corrector_eps:     float = 2e-5   # Langevin step size (paper tuning)
    predictor_type:    str   = "reverse_diffusion"   # or "euler_maruyama"


# ── Probability flow ODE ──────────────────────────────────────────────────────
# §4.1 / §5: every diffusion SDE has a deterministic counterpart ODE with the same
# marginal distributions p_t(x):
#   dx = [f(x,t) - ½ g(t)^2 ∇_x log p_t(x)] dt
# This ODE can be solved with any ODE solver.
# Key capability: exact log-likelihood computation via the instantaneous change of
# variables formula (instantaneous change of variables / Eq. 3 in §5):
#   log p_0(x) = log p_T(x̃) + ∫_0^T tr(∂[f - ½g^2 ∇ log p]/∂x) dt

def probability_flow_ode_drift(
    x:     np.ndarray,
    t:     float,
    sde:   ItoSDE,
    score: np.ndarray,   # s_θ(x, t) ≈ ∇_x log p_t(x)
) -> np.ndarray:
    """
    §4.1 Eq. (13): deterministic ODE drift with same marginals as reverse SDE.
    drift_ODE = f(x, t) - ½ g(t)^2 * score(x, t).
    """
    f_val = sde.drift(x, t)
    g_val = sde.diffusion(t)
    return f_val - 0.5 * g_val ** 2 * score


# ── Controllable generation ───────────────────────────────────────────────────
# §7: classifier-based guidance — multiply score by a class-conditional likelihood.
# ∇_x log p(x_t | y) = ∇_x log p_t(x_t) + ∇_x log p(y | x_t)
# The classifier p(y | x_t) is trained on noisy images at all t.
# The classifier gradient steers sampling toward a target class.

def classifier_guided_score(
    unconditional_score: np.ndarray,   # s_θ(x_t, t)
    classifier_grad:     np.ndarray,   # ∇_x log p(y | x_t) from a noisy classifier
    guidance_scale:      float = 1.0,  # strength of the conditioning signal
) -> np.ndarray:
    """§7: combine score and classifier gradient for conditional generation."""
    return unconditional_score + guidance_scale * classifier_grad


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_vesde_zero_drift() -> None:
    # §4 Eq. (10): VE SDE has zero drift
    sde = VESDE(sigma_min=0.01, sigma_max=50.0)
    x = np.random.randn(3, 32, 32)
    drift = sde.drift(x, 0.5)
    assert np.allclose(drift, 0.0)


def test_example_vpsde_drift_sign() -> None:
    # §4 Eq. (11): VP SDE drift opposes x (shrinks it toward 0)
    sde = VPSDE()
    x = np.ones((4,))
    drift = sde.drift(x, 0.5)
    assert np.all(drift < 0)   # -½ β(t) x < 0 when x > 0


def test_example_reverse_sde_drift_shape() -> None:
    # §3 Eq. (6): reverse drift has same shape as x
    sde   = VPSDE()
    x     = np.random.randn(3, 32, 32)
    score = np.random.randn(3, 32, 32)
    rev   = reverse_sde_drift(x, t=0.5, sde=sde, score=score)
    assert rev.shape == x.shape


def test_example_langevin_step_shape() -> None:
    # §6: Langevin corrector step preserves shape
    x     = np.random.randn(3, 32, 32)
    score = np.zeros_like(x)
    x_new = langevin_corrector_step(x, score, eps=2e-5)
    assert x_new.shape == x.shape


def test_example_ode_drift_vs_sde_drift() -> None:
    # §4.1: ODE drift = f - ½ g^2 score; SDE reverse drift = f - g^2 score
    sde   = VPSDE()
    x     = np.random.randn(4,)
    score = np.ones(4,)
    t     = 0.5
    ode_drift = probability_flow_ode_drift(x, t, sde, score)
    sde_drift = reverse_sde_drift(x, t, sde, score)
    g_val = sde.diffusion(t)
    # difference should be ½ g^2 * score
    diff = sde_drift - ode_drift
    assert np.allclose(diff, -0.5 * g_val ** 2 * score)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: architecture of s_θ — NCSNv2 / DDPM U-Net with time conditioning (App B);
#            same U-Net pattern as DDPM; code would be redundant
# uncovered: FID / IS / likelihood tables (§6, Tables 1-2) — empirical benchmarking
#            across CIFAR-10, CelebA-HQ, LSUN; quantitative results
# uncovered: truncated SNR weighting for λ(t) (§4.2) — variance reduction technique
#            for the training objective; engineering detail
# uncovered: reverse diffusion predictor vs. Euler-Maruyama comparison (§6 App E)
#            — numerical ablation; same formulas modelled above
# uncovered: image inpainting and colorization via conditional reverse SDE (§7)
#            — same score network, different conditioning at each step; inference-time trick
