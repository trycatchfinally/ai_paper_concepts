"""
Ho et al. (2020) — "Denoising Diffusion Probabilistic Models"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any
import numpy as np


# ── Forward process: diffusing data to noise ──────────────────────────────────
# §2: q(x_{1:T} | x_0) = ∏_{t=1}^T q(x_t | x_{t-1})
# Each step adds a small amount of Gaussian noise with variance β_t.
# q(x_t | x_{t-1}) = N(x_t; √(1-β_t) x_{t-1}, β_t I)
# The schedule β_1 < β_2 < … < β_T is fixed (not learned).
# Paper: T = 1000, β_1 = 1e-4, β_T = 0.02, linear schedule.

@dataclass
class NoiseSchedule:
    """§2: linear noise variance schedule β_1, …, β_T."""
    T:       int   = 1000    # number of diffusion steps
    beta_1:  float = 1e-4   # smallest noise variance
    beta_T:  float = 0.02   # largest noise variance

    def betas(self) -> np.ndarray:
        """Linear schedule from β_1 to β_T (inclusive)."""
        return np.linspace(self.beta_1, self.beta_T, self.T)   # (T,)

    def alphas(self) -> np.ndarray:
        """α_t = 1 - β_t (§2 notation)."""
        return 1.0 - self.betas()

    def alpha_bars(self) -> np.ndarray:
        """ᾱ_t = ∏_{s=1}^t α_s — cumulative product (§2 Eq. 4)."""
        return np.cumprod(self.alphas())   # (T,)


# ── Closed-form marginal q(x_t | x_0) ────────────────────────────────────────
# §2 Eq. (4): q(x_t | x_0) = N(x_t; √ᾱ_t x_0, (1 - ᾱ_t) I)
# Key reparameterisation: x_t = √ᾱ_t x_0 + √(1-ᾱ_t) ε,  ε ~ N(0, I).
# Allows sampling x_t directly from x_0 in one step — no need to iterate.
# This is the training data source: sample (x_0, t, ε) then regress ε.

def q_sample(
    x0:       np.ndarray,   # original clean image x_0
    alpha_bar: float,        # ᾱ_t for the chosen timestep t
    eps:      np.ndarray | None = None,   # optional pre-sampled noise
) -> tuple[np.ndarray, np.ndarray]:
    """
    §2 Eq. (4): sample x_t ~ q(x_t | x_0) in one shot.
    Returns (x_t, ε) — the noisy image and the noise that was added.
    """
    if eps is None:
        eps = np.random.randn(*x0.shape)
    x_t = np.sqrt(alpha_bar) * x0 + np.sqrt(1.0 - alpha_bar) * eps
    return x_t, eps


# ── Reverse process: learned denoising ───────────────────────────────────────
# §2: p_θ(x_{0:T}) = p(x_T) ∏_{t=1}^T p_θ(x_{t-1} | x_t)
# p(x_T) = N(0, I) — pure noise at the start of generation.
# p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), Σ_θ(x_t, t))
# Paper: Σ_θ is fixed (not learned); two choices: β_t I or β̃_t I.

@dataclass
class ReverseProcessConfig:
    """§2: parameterisation choices for p_θ(x_{t-1} | x_t)."""
    variance_type: str = "fixed_small"   # "fixed_small" (β̃_t) or "fixed_large" (β_t)


def posterior_variance(
    betas: np.ndarray,      # (T,) — β_t schedule
    alpha_bars: np.ndarray, # (T,) — ᾱ_t schedule
) -> np.ndarray:
    """
    §2 Eq. (7): β̃_t = (1-ᾱ_{t-1})/(1-ᾱ_t) * β_t — posterior variance.
    β̃_1 = β_1 (boundary condition: ᾱ_0 = 1 by convention).
    This is the "fixed small" choice; numerically better for x_0 ~ deterministic.
    """
    alpha_bar_prev = np.concatenate([[1.0], alpha_bars[:-1]])  # ᾱ_{t-1} (shifted)
    result: np.ndarray[Any, np.dtype[Any]] = (1.0 - alpha_bar_prev) / (1.0 - alpha_bars) * betas
    return result   # (T,)


# ── ε-prediction parameterisation ─────────────────────────────────────────────
# §3.2: instead of directly predicting μ_θ(x_t, t), the network ε_θ predicts
# the noise ε that was added.  Then μ_θ is recovered via Eq. (11):
#   μ̃_θ(x_t, t) = (1/√α_t) * (x_t - β_t/√(1-ᾱ_t) * ε_θ(x_t, t))
# Paper: ε-prediction outperforms direct μ prediction empirically.

def predict_mean_from_eps(
    x_t:       np.ndarray,   # noisy image at step t
    eps_pred:  np.ndarray,   # ε_θ(x_t, t) — network's noise prediction
    alpha_t:   float,         # α_t
    alpha_bar_t: float,       # ᾱ_t
    beta_t:    float,         # β_t
) -> np.ndarray:
    """
    §3 Eq. (11): recover predicted mean μ̃_θ from ε_θ prediction.
    Used during the reverse sampling loop.
    """
    coef = beta_t / np.sqrt(1.0 - alpha_bar_t)
    result: np.ndarray[Any, np.dtype[Any]] = (x_t - coef * eps_pred) / np.sqrt(alpha_t)
    return result


# ── Simplified training objective ─────────────────────────────────────────────
# §3.4 Eq. (14): L_simple = E_{t, x_0, ε} [ ||ε - ε_θ(x_t, t)||^2 ]
# Simplified form of the variational lower bound (ELBO) that drops time-dependent
# weighting — paper finds this empirically better than the full ELBO.
# Training: sample t ~ Uniform(1, T), sample ε ~ N(0, I), compute x_t via q-sample,
# then minimise L1/L2 between ε and ε_θ(x_t, t).

def l_simple(
    eps_true: np.ndarray,    # ε sampled from N(0, I)
    eps_pred: np.ndarray,    # ε_θ(√ᾱ_t x_0 + √(1-ᾱ_t) ε, t) — network output
) -> float:
    """§3.4 Eq. (14): unweighted MSE between true and predicted noise."""
    return float(np.mean((eps_true - eps_pred) ** 2))


# ── DDPM sampling algorithm ───────────────────────────────────────────────────
# §3.3 / Algorithm 2: ancestral sampling from p_θ.
# Start at x_T ~ N(0, I); for t = T, T-1, …, 1:
#   1. predict ε_θ(x_t, t)
#   2. compute μ̃_θ from predicted noise
#   3. add scaled noise (if t > 1) for stochasticity
# At t=1, no noise is added (final step is deterministic).

def ddpm_sample_step(
    x_t:         np.ndarray,   # current noisy image at step t
    eps_pred:    np.ndarray,   # ε_θ(x_t, t) from the noise network
    t:           int,           # current timestep (1-indexed, t >= 1)
    alpha_t:     float,
    alpha_bar_t: float,
    beta_t:      float,
    var_t:       float,         # posterior variance β̃_t or β_t
) -> np.ndarray:
    """
    §Algorithm 2: one reverse diffusion step.
    Returns x_{t-1} ~ p_θ(x_{t-1} | x_t).
    """
    mean = predict_mean_from_eps(x_t, eps_pred, alpha_t, alpha_bar_t, beta_t)
    if t == 1:
        return mean   # no noise at final step
    noise = np.random.randn(*x_t.shape)
    result: np.ndarray[Any, np.dtype[Any]] = mean + np.sqrt(var_t) * noise
    return result


# ── U-Net backbone and time embedding ─────────────────────────────────────────
# §3 / Appendix B: ε_θ is implemented as a U-Net with:
#   - residual blocks at each resolution
#   - attention layers at 16×16 resolution
#   - sinusoidal timestep embedding injected into every residual block
# Architecture borrowed from PixelCNN++ (Salimans 2017).

def sinusoidal_time_embedding(t: int, dim: int = 128) -> np.ndarray:
    """
    §3 / App B: sinusoidal positional encoding for timestep t.
    Same formula as Transformer positional encoding (Vaswani 2017).
    embedding[2i]   = sin(t / 10000^{2i/d})
    embedding[2i+1] = cos(t / 10000^{2i/d})
    """
    assert dim % 2 == 0
    half = dim // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half) / half)   # (half,)
    args  = t * freqs                                             # (half,)
    return np.concatenate([np.sin(args), np.cos(args)])           # (dim,)


# ── Connection to score matching and Langevin dynamics ────────────────────────
# §3.3 / App D: ε_θ(x_t, t) / √(1-ᾱ_t) ≈ -∇_{x_t} log q(x_t)
# The trained noise predictor implicitly learns the score function (gradient of log density).
# Reverse diffusion then corresponds to annealed Langevin dynamics.
# Connection to Song & Ermon (2019) NCSN: both learn score functions; DDPM's reverse
# process is a discrete-time approximation of the score-based SDE reversal.

def score_from_eps(eps_pred: np.ndarray, alpha_bar_t: float) -> np.ndarray:
    """
    §3.3 Eq. (15): approximate score ∇_x log q(x_t) from noise prediction.
    score ≈ -ε_θ / √(1 - ᾱ_t)
    """
    result: np.ndarray[Any, np.dtype[Any]] = -eps_pred / np.sqrt(1.0 - alpha_bar_t)
    return result


# ── Progressive lossy decompression interpretation ────────────────────────────
# §4 / App C: the reverse process can be seen as progressive decoding.
# x_T is a maximally lossy code (pure noise);
# each reverse step is a decompression that adds more detail.
# Connection: DDPM ≈ a sequence of T autoencoders where each one
# decodes a slightly less-noisy code.

@dataclass
class ProgressiveDecompression:
    """§4 / App C: interpretation of DDPM as a lossy codec stack."""
    T: int   # number of "codec stages"

    def information_per_stage(self, alpha_bars: np.ndarray) -> np.ndarray:
        """
        Approximate bits of information revealed at each reverse step.
        ΔI_t ≈ -Δ log(1 - ᾱ_t) — more information recovered at small-noise steps.
        """
        log_scale = np.log(1.0 - alpha_bars)
        return -np.diff(log_scale, prepend=0.0)   # (T,) — information per step


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_alpha_bar_endpoint() -> None:
    # §2: ᾱ_T should be very small (nearly pure noise at T=1000, β_T=0.02)
    sched = NoiseSchedule()
    abars = sched.alpha_bars()
    assert abars[-1] < 0.01   # ᾱ_1000 ≈ 4.3e-5 (essentially zero)
    assert abs(abars[0] - (1.0 - 1e-4)) < 1e-9   # ᾱ_1 = α_1 = 1 - β_1


def test_example_q_sample_shape() -> None:
    # §2 Eq. (4): q-sample preserves image shape
    x0 = np.random.randn(3, 32, 32)
    xt, eps = q_sample(x0, alpha_bar=0.5)
    assert xt.shape == x0.shape
    assert eps.shape == x0.shape


def test_example_l_simple_zero() -> None:
    # §3.4: perfect prediction → loss = 0
    eps = np.random.randn(2, 3, 32, 32)
    loss = l_simple(eps_true=eps, eps_pred=eps)
    assert abs(loss) < 1e-9


def test_example_sinusoidal_embedding_shape() -> None:
    # §3 / App B: timestep embedding has the requested dimension
    emb = sinusoidal_time_embedding(t=500, dim=128)
    assert emb.shape == (128,)


def test_example_score_from_eps() -> None:
    # §3.3: score has same shape as the noise prediction
    eps_pred = np.random.randn(3, 32, 32)
    score    = score_from_eps(eps_pred, alpha_bar_t=0.5)
    assert score.shape == eps_pred.shape
    expected = -eps_pred / np.sqrt(0.5)
    assert np.allclose(score, expected)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full ELBO derivation (§3 Eq. 5-13) — mathematical derivation of the
#            variational lower bound and its individual L_t terms; covered in §3 prose
# uncovered: U-Net architecture details (App B) — group norm, attention at 16×16,
#            residual block structure; architecture engineering, not the probabilistic contribution
# uncovered: CelebA-HQ / LSUN / CIFAR-10 sample quality (§4) — FID scores and
#            sample grids; empirical benchmarking
# uncovered: log-likelihood evaluation via importance sampling (§4.3 / App E) —
#            computing NLL using the trained model; evaluation methodology
# uncovered: interpolation in latent space (§4.4) — spherical interpolation of x_T;
#            qualitative capability, same model
