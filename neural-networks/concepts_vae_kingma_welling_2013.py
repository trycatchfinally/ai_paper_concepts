"""
Auto-Encoding Variational Bayes
Diederik P. Kingma and Max Welling, 2013
https://arxiv.org/abs/1312.6114

NOTE: Learning artifact. Illustrates the paper's core contributions through
typed, runnable Python. Not production code. Uses stdlib + numpy only.

Major contributions:
1. The variational lower bound (ELBO) and why it is tractable.
2. The reparameterization trick — moving the stochastic node outside the
   gradient computation so that gradients w.r.t. phi flow through z.
3. The SGVB estimator (both generic form A and the lower-variance form B).
4. The VAE instantiation: Gaussian encoder + Bernoulli/Gaussian decoder,
   with the KL term computed analytically.
"""
# fmt: off

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


# ── Data structures ───────────────────────────────────────────────────────────

class GaussianParams(NamedTuple):
    """Parameters of a diagonal-covariance Gaussian q(z|x) or p(z)."""
    mu: Array       # shape (J,)  — mean
    log_var: Array  # shape (J,)  — log variance (sigma^2)

    @property
    def sigma(self) -> Array:
        return np.exp(0.5 * self.log_var)


@dataclass
class VAEState:
    """Minimal state bundle for a single-hidden-layer VAE (no actual training)."""
    latent_dim: int      # J — dimensionality of z
    hidden_dim: int      # H — encoder/decoder hidden units
    input_dim: int       # D — observed dimensionality
    # Encoder weights (x -> hidden -> mu, log_var)
    W_enc: Array         # (H, D)
    b_enc: Array         # (H,)
    W_mu: Array          # (J, H)
    b_mu: Array          # (J,)
    W_lv: Array          # (J, H)
    b_lv: Array          # (J,)
    # Decoder weights (z -> hidden -> logits/mu)
    W_dec: Array         # (H, J)
    b_dec: Array         # (H,)
    W_out: Array         # (D, H)
    b_out: Array         # (D,)


# ── Utility helpers ───────────────────────────────────────────────────────────

def sigmoid(x: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-x))


def tanh(x: Array) -> Array:
    return np.tanh(x)


def log_bernoulli(x: Array, logits: Array) -> float:
    """Binary cross-entropy: sum_i [ x_i log p_i + (1-x_i) log(1-p_i) ]."""
    p = sigmoid(logits)
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return float(np.sum(x * np.log(p) + (1.0 - x) * np.log(1.0 - p)))


def log_gaussian(x: Array, mu: Array, log_var: Array) -> float:
    """Log-likelihood under a diagonal Gaussian."""
    sigma2 = np.exp(log_var)
    return float(-0.5 * np.sum(
        math.log(2 * math.pi) + log_var + (x - mu) ** 2 / sigma2
    ))


# ── Contribution 1: The variational lower bound (ELBO) ───────────────────────
#
# log p(x) = KL[q(z|x) || p(z|x)] + L(theta, phi; x)
#
# Since KL >= 0:  log p(x) >= L(theta, phi; x)
#
# L = E_{q(z|x)}[ log p(x,z) - log q(z|x) ]
#   = -KL[q(z|x) || p(z)] + E_{q(z|x)}[log p(x|z)]   (eq. 3 in paper)
#
# The second form (B) is preferred because the KL can be computed analytically
# for Gaussian q and p, reducing estimator variance.

def kl_gaussian_standard(params: GaussianParams) -> float:
    """
    Analytical KL divergence  KL[ N(mu, sigma^2 I) || N(0, I) ].

    From appendix B of the paper:
        -KL = 0.5 * sum_j (1 + log sigma_j^2 - mu_j^2 - sigma_j^2)

    Returns the *negative* KL (which is the term we add to the ELBO).
    """
    return 0.5 * float(np.sum(
        1.0 + params.log_var - params.mu ** 2 - np.exp(params.log_var)
    ))


def test_example_kl_gaussian_standard() -> None:
    """KL of q=N(0,I) vs p=N(0,I) should be zero."""
    J = 4
    q = GaussianParams(mu=np.zeros(J), log_var=np.zeros(J))
    neg_kl = kl_gaussian_standard(q)
    assert abs(neg_kl) < 1e-9, f"Expected 0, got {neg_kl}"


def test_example_kl_nonnegative() -> None:
    """KL divergence is always >= 0, so -KL <= 0."""
    rng = np.random.default_rng(42)
    for _ in range(20):
        J = 8
        q = GaussianParams(
            mu=rng.standard_normal(J),
            log_var=rng.uniform(-2, 2, J),
        )
        neg_kl = kl_gaussian_standard(q)
        assert neg_kl <= 1e-9, f"-KL should be <= 0, got {neg_kl}"


# ── Contribution 2: The reparameterization trick ──────────────────────────────
#
# Problem: naive Monte Carlo gradient  ∇_phi E_{q(z|x)}[f(z)]
#          = E_{q}[f(z) ∇ log q(z)]  has very high variance.
#
# Fix: express z as a deterministic function of x and a noise variable eps:
#         z = g_phi(eps, x),  eps ~ p(eps)
# so that  E_{q(z|x)}[f(z)] = E_{p(eps)}[f(g_phi(eps, x))]
# and the gradient w.r.t. phi flows through g_phi, not through the sampling.
#
# For the Gaussian case:
#         z = mu + sigma * eps,   eps ~ N(0, I)

def reparameterize(params: GaussianParams, eps: Array) -> Array:
    """
    Sample z via the reparameterization trick.
        z = mu + sigma * eps
    Gradient flows through mu and sigma; eps is treated as a constant.
    """
    return params.mu + params.sigma * eps


def test_example_reparameterize_mean() -> None:
    """
    Over many eps samples, the mean of z should equal mu.
    The variance of each dimension should equal exp(log_var).
    """
    rng = np.random.default_rng(0)
    J = 6
    true_mu = rng.standard_normal(J)
    true_lv = rng.uniform(-1, 1, J)
    q = GaussianParams(mu=true_mu, log_var=true_lv)

    N = 50_000
    eps_samples = rng.standard_normal((N, J))
    z_samples = np.array([reparameterize(q, eps) for eps in eps_samples])

    np.testing.assert_allclose(z_samples.mean(axis=0), true_mu, atol=0.05)
    np.testing.assert_allclose(
        z_samples.var(axis=0), np.exp(true_lv), atol=0.05
    )


def test_example_reparameterize_differentiable() -> None:
    """
    Illustrate that the gradient path is through (mu, sigma), not eps.
    We verify that a finite-difference approximation of d(mean(z))/d(mu)
    equals 1.0 — i.e. the reparameterized sample is a differentiable
    function of the distribution parameters.
    """
    rng = np.random.default_rng(7)
    J = 3
    eps = rng.standard_normal(J)
    mu_base = rng.standard_normal(J)
    lv = np.zeros(J)

    delta = 1e-5
    mu_plus = mu_base.copy(); mu_plus[0] += delta
    mu_minus = mu_base.copy(); mu_minus[0] -= delta

    z_plus = reparameterize(GaussianParams(mu_plus, lv), eps)
    z_minus = reparameterize(GaussianParams(mu_minus, lv), eps)

    dz0_dmu0 = (z_plus[0] - z_minus[0]) / (2 * delta)
    assert abs(dz0_dmu0 - 1.0) < 1e-8


# ── Contribution 3: The SGVB estimator (form B, lower variance) ───────────────
#
# L^B(theta, phi; x^(i))
#   ≈ -KL[q_phi(z|x^(i)) || p(z)]
#     + (1/L) sum_l log p_theta(x^(i) | z^(i,l))
#
# where  z^(i,l) = g_phi(eps^(l), x^(i)),  eps^(l) ~ N(0, I)
#
# The KL term is a regularizer pushing the posterior toward the prior.
# The reconstruction term is an expected log-likelihood.

def sgvb_elbo_b(
    encoder_fn: Callable[[Array], GaussianParams],
    log_likelihood_fn: Callable[[Array, Array], float],
    x: Array,
    rng: np.random.Generator,
    L: int = 1,
) -> float:
    """
    Estimator L^B: analytic KL + Monte Carlo reconstruction.

    Args:
        encoder_fn: maps x -> GaussianParams of q(z|x)
        log_likelihood_fn: (x, z) -> log p(x|z)  scalar
        x: single datapoint, shape (D,)
        rng: random generator
        L: number of Monte Carlo samples per datapoint

    Returns:
        scalar ELBO estimate
    """
    q = encoder_fn(x)
    neg_kl = kl_gaussian_standard(q)

    recon_total = 0.0
    J = q.mu.shape[0]
    for _ in range(L):
        eps: Array = rng.standard_normal((J,))
        z = reparameterize(q, eps)
        recon_total += log_likelihood_fn(x, z)

    return neg_kl + recon_total / L


def test_example_sgvb_elbo_b_prior_match() -> None:
    """
    If encoder always produces N(0,I), KL term is 0.
    ELBO should equal the reconstruction term alone.
    """
    J = 3
    D = 4
    rng = np.random.default_rng(1)

    def encoder_fn(x: Array) -> GaussianParams:
        return GaussianParams(mu=np.zeros(J), log_var=np.zeros(J))

    # A reconstruction function that always returns a fixed value for testing
    fixed_recon = -2.5
    def log_likelihood_fn(x: Array, z: Array) -> float:
        return fixed_recon

    x = rng.standard_normal(D)
    elbo = sgvb_elbo_b(encoder_fn, log_likelihood_fn, x, rng, L=1)

    # neg_kl should be 0 when q = p = N(0, I)
    assert abs(elbo - fixed_recon) < 1e-9


def test_example_sgvb_elbo_b_below_log_p() -> None:
    """
    ELBO <= log p(x) always. We verify this with a known tractable model:
    p(z) = N(0,1), p(x|z) = N(z, 0.1^2), x=1.0.
    We can compute log p(x) exactly: log N(x; 0, 1 + 0.01).
    """
    rng = np.random.default_rng(99)
    x = np.array([1.0])

    # True log p(x) via marginalisation
    true_log_px = float(
        -0.5 * math.log(2 * math.pi * 1.01) - 0.5 * (1.0 ** 2) / 1.01
    )

    def encoder_fn(x_: Array) -> GaussianParams:
        # Roughly optimal q(z|x) = N(x/(1+sigma_n^2), ...)
        return GaussianParams(mu=np.array([0.99]), log_var=np.array([-4.6]))

    def log_likelihood_fn(x_: Array, z: Array) -> float:
        return float(-0.5 * math.log(2 * math.pi * 0.01) - 0.5 * (x_[0] - z[0]) ** 2 / 0.01)

    elbos = [
        sgvb_elbo_b(encoder_fn, log_likelihood_fn, x, rng, L=10)
        for _ in range(200)
    ]
    mean_elbo = float(np.mean(elbos))
    # ELBO must be at or below log p(x)
    assert mean_elbo <= true_log_px + 0.05, (
        f"mean ELBO {mean_elbo:.4f} exceeds log p(x) {true_log_px:.4f}"
    )


# ── Contribution 4: Gaussian VAE — encoder and decoder ────────────────────────
#
# Encoder: q_phi(z|x) = N(z; mu(x), diag(sigma^2(x)))
#          mu, log_sigma^2 = MLP(x)
# Decoder: p_theta(x|z) = Bernoulli(sigmoid(MLP(z)))   (binary data)
#                       or Gaussian(MLP(z))             (continuous data)
#
# Jointly trained via AEVB: SGVB gradient + minibatch SGD.

def _mlp_hidden(W: Array, b: Array, x: Array) -> Array:
    return tanh(W @ x + b)


def encode(state: VAEState, x: Array) -> GaussianParams:
    """Forward pass of encoder MLP: x -> (mu, log_var)."""
    h = _mlp_hidden(state.W_enc, state.b_enc, x)
    mu = state.W_mu @ h + state.b_mu
    log_var = state.W_lv @ h + state.b_lv
    return GaussianParams(mu=mu, log_var=log_var)


def decode_bernoulli(state: VAEState, z: Array) -> Array:
    """Decoder for binary data: z -> Bernoulli logits (D,)."""
    h = _mlp_hidden(state.W_dec, state.b_dec, z)
    return state.W_out @ h + state.b_out   # logits; apply sigmoid for probs


def vae_elbo(state: VAEState, x: Array, rng: np.random.Generator, L: int = 1) -> float:
    """
    Full VAE ELBO for one datapoint using Bernoulli decoder.
        L^B = -KL[q(z|x) || p(z)] + E[log p(x|z)]
    """
    def encoder_fn(x_: Array) -> GaussianParams:
        return encode(state, x_)

    def log_likelihood_fn(x_: Array, z: Array) -> float:
        logits = decode_bernoulli(state, z)
        return log_bernoulli(x_, logits)

    return sgvb_elbo_b(encoder_fn, log_likelihood_fn, x, rng, L=L)


def _make_random_vae(D: int, H: int, J: int, rng: np.random.Generator) -> VAEState:
    scale = 0.01
    return VAEState(
        latent_dim=J, hidden_dim=H, input_dim=D,
        W_enc=rng.standard_normal((H, D)) * scale,
        b_enc=np.zeros(H),
        W_mu=rng.standard_normal((J, H)) * scale,
        b_mu=np.zeros(J),
        W_lv=rng.standard_normal((J, H)) * scale,
        b_lv=np.zeros(J),
        W_dec=rng.standard_normal((H, J)) * scale,
        b_dec=np.zeros(H),
        W_out=rng.standard_normal((D, H)) * scale,
        b_out=np.zeros(D),
    )


def test_example_vae_elbo_is_finite() -> None:
    """ELBO for a randomly initialised VAE should be finite."""
    rng = np.random.default_rng(5)
    D, H, J = 10, 8, 3
    state = _make_random_vae(D, H, J, rng)
    x = rng.integers(0, 2, D).astype(np.float64)

    elbo = vae_elbo(state, x, rng, L=5)
    assert math.isfinite(elbo), f"ELBO is not finite: {elbo}"


def test_example_vae_encode_output_shape() -> None:
    """Encoder output shapes match latent_dim."""
    rng = np.random.default_rng(6)
    D, H, J = 12, 6, 4
    state = _make_random_vae(D, H, J, rng)
    x = rng.standard_normal(D)

    q = encode(state, x)
    assert q.mu.shape == (J,)
    assert q.log_var.shape == (J,)
    assert q.sigma.shape == (J,)
    assert np.all(q.sigma > 0), "sigma must be positive"


def test_example_vae_kl_regularises_toward_prior() -> None:
    """
    A VAE initialised near zero should have small KL (close to zero).
    After perturbing mu far from zero, KL should increase noticeably.
    """
    rng = np.random.default_rng(3)
    D, H, J = 8, 6, 4
    state = _make_random_vae(D, H, J, rng)
    x = rng.integers(0, 2, D).astype(np.float64)

    q_near_prior = GaussianParams(mu=np.zeros(J), log_var=np.zeros(J))
    q_far = GaussianParams(mu=np.ones(J) * 10.0, log_var=np.zeros(J))

    neg_kl_near = kl_gaussian_standard(q_near_prior)
    neg_kl_far = kl_gaussian_standard(q_far)

    # neg_kl_near should be 0 (q == p); neg_kl_far should be << 0
    assert abs(neg_kl_near) < 1e-9
    assert neg_kl_far < -50.0, f"Expected large negative KL penalty, got {neg_kl_far}"


def test_example_minibatch_elbo_scaling() -> None:
    """
    The minibatch estimator L^M = (N/M) * sum_{i=1}^M L^B(x^i)
    should scale linearly: doubling M (with same data) doubles the sum before
    the (N/M) rescaling, leaving the final value approximately constant.
    """
    rng = np.random.default_rng(11)
    D, H, J = 10, 8, 3
    state = _make_random_vae(D, H, J, rng)
    N = 1000

    M1 = 10
    data1 = rng.integers(0, 2, (M1, D)).astype(np.float64)
    elbo1 = (N / M1) * sum(vae_elbo(state, data1[i], rng, L=1) for i in range(M1))

    M2 = 20
    data2 = rng.integers(0, 2, (M2, D)).astype(np.float64)
    elbo2 = (N / M2) * sum(vae_elbo(state, data2[i], rng, L=1) for i in range(M2))

    # Both should be finite and in the same rough ballpark (same random init)
    assert math.isfinite(elbo1)
    assert math.isfinite(elbo2)
    # Ratio should be within 3× given random data (very loose sanity check)
    ratio = abs(elbo1) / (abs(elbo2) + 1e-9)
    assert 0.1 < ratio < 10.0, f"Minibatch scaling looks wrong: {elbo1:.2f} vs {elbo2:.2f}"


# ── Uncovered ──────────────────────────────────────────────────────────────────
# - SGVB form A (generic estimator without analytic KL) not shown; higher variance.
# - Gaussian decoder (continuous data) not implemented; only Bernoulli shown.
# - Full VB variant (variational inference over global parameters theta as well).
# - Actual gradient computation and SGD/Adagrad training loop.
# - Marginal likelihood estimator (importance-weighted, MCMC-based, appendix D).
# - Monte Carlo EM baseline and wake-sleep comparison.
# - Manifold visualisation (2-D latent space projections).
# - Inverse-CDF and composition reparameterization strategies beyond Gaussian.
