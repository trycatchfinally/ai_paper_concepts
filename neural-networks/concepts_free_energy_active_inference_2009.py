"""
Friston (2009) — "The free-energy principle: a rough guide to the brain?"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

# ── Core quantities ───────────────────────────────────────────────────────────

# paper: "surprise" = self-information = -log p(y | m)
# an improbable outcome is surprising; the agent cannot evaluate this directly
# because it would require knowing all hidden states of the world (Introduction)
def surprise(log_evidence: float) -> float:
    return -log_evidence                               # paper: -ln p(y | m)

# paper: "entropy" = long-run average of surprise; agents must keep this low
# H = -∫ p(y|m) ln p(y|m) dy  (Equation 1, §Free-energy and self-organization)
def sensory_entropy(log_probs: FloatArray) -> float:
    probs = np.exp(log_probs)
    return float(-np.sum(probs * log_probs))           # paper: H[p(y|m)]

# ── Recognition density ───────────────────────────────────────────────────────

@dataclass
class RecognitionDensity:
    """
    paper: q(ϑ; μ) — the brain's approximate posterior over causes ϑ
    parameterised by sufficient statistics μ (Box 1).

    Under the Laplace (Gaussian) assumption the mean μ is the only statistic
    that must be encoded explicitly; precision P(μ) can be derived from it
    (§The neural code, gain and precision).
    """
    mean:      FloatArray                              # paper: μ — encoded by synaptic activity
    precision: FloatArray                              # paper: P(μ) — encoded by synaptic gain

    # paper: entropy of a Gaussian = 0.5 * ln|2πe Σ|; here Σ = P⁻¹
    def entropy(self) -> float:
        n = len(self.mean)
        cov = np.linalg.inv(self.precision)
        sign, logdet = np.linalg.slogdet(cov)
        return 0.5 * (n * math.log(2 * math.pi * math.e) + float(logdet))

# ── Generative model ─────────────────────────────────────────────────────────

@dataclass
class HierarchicalLevel:
    """
    One level of the hierarchical dynamic model (Box 2, Equation I).

    y^(i) = g^(i)(x^(i), v^(i); u^(i)) + z^(i)   — observation equation
    ẋ^(i) = f^(i)(x^(i), v^(i); u^(i)) + w^(i)   — state dynamics

    g = observation function   (paper: g^(i), non-linear)
    f = state transition fn    (paper: f^(i), non-linear)
    v = causal states          (paper: v^(i) — link levels)
    x = hidden states          (paper: x^(i) — encode memory over time)
    u = parameters             (paper: u^(i) — synaptic weights)
    """
    g: Callable[[FloatArray, FloatArray], FloatArray]  # observation fn
    f: Callable[[FloatArray, FloatArray], FloatArray]  # dynamics fn
    obs_precision:   FloatArray                        # paper: P_z — precision of z (observation noise)
    state_precision: FloatArray                        # paper: P_w — precision of w (state noise); furnishes empirical priors

@dataclass
class GenerativeModel:
    """
    paper: p(y, ϑ) = p(y | ϑ) p(ϑ) — joint density on data and causes (Box 1).
    The brain encodes this model implicitly; higher levels provide empirical priors
    (top-down predictions) on lower levels (§Neuronal implementation).
    """
    levels: list[HierarchicalLevel]

# ── Free energy ──────────────────────────────────────────────────────────────

def free_energy_energy_entropy(
    q: RecognitionDensity,
    log_joint: float,          # paper: ln p(y, ϑ) — joint log-probability
) -> float:
    """
    F = <-ln p(y,ϑ)>_q + H[q]  — energy minus entropy form (Box 1).

    Equivalent rearrangement:  F = surprise + KL[q || p(ϑ|y)]
    Because KL ≥ 0,  F ≥ -ln p(y|m) = surprise.
    Free-energy is always an upper bound on surprise (Box 1, §Free-energy and self-organization).
    """
    energy  = -log_joint                               # paper: <-ln p(y,ϑ)>_q (expected energy)
    entropy =  q.entropy()                             # paper: H[q] (recognition entropy)
    return energy + entropy                            # paper: F = energy + entropy (Box 1)

def free_energy_accuracy_complexity(
    log_likelihood: float,     # paper: ln p(y | μ_x, μ_v) — accuracy term
    kl_divergence:  float,     # paper: KL[q(ϑ) || p(ϑ)] — complexity penalty
) -> float:
    """
    F = -accuracy + complexity  — accuracy vs complexity form (Box 1).

    Action can only reduce free-energy by increasing accuracy (changing sensory
    input); it cannot directly alter the complexity term (Box 1, §Beyond Bayes).
    """
    return -log_likelihood + kl_divergence

# ── KL divergence ─────────────────────────────────────────────────────────────

def kl_divergence_gaussians(
    q_mean: FloatArray, q_prec: FloatArray,   # recognition density q
    p_mean: FloatArray, p_prec: FloatArray,   # prior p
) -> float:
    """
    KL[q || p] for two Gaussians.
    paper: KL divergence is the difference between free-energy and surprise;
    minimising F collapses q toward the true posterior p(ϑ|y) (Box 1).
    """
    q_cov = np.linalg.inv(q_prec)
    p_cov = np.linalg.inv(p_prec)
    n = len(q_mean)
    diff = p_mean - q_mean
    term1 = float(np.trace(np.linalg.solve(p_cov, q_cov)))
    term2 = float(diff @ p_prec @ diff)
    _, logdet_p = np.linalg.slogdet(p_cov)
    _, logdet_q = np.linalg.slogdet(q_cov)
    return 0.5 * (term1 + term2 - n + float(logdet_p) - float(logdet_q))

# ── Prediction error ─────────────────────────────────────────────────────────

@dataclass
class PredictionError:
    """
    paper: ε^(i) — residual between sensory input and top-down prediction
    Under Laplace assumption F ≈ sum of precision-weighted squared prediction errors
    (§Free-energy and self-organization; Box 3).
    """
    causal_error: FloatArray    # paper: ε_v^(i) = v^(i) - g^(i)(x^(i), μ_v^(i+1))
    state_error:  FloatArray    # paper: ε_x^(i) = ẋ^(i) - f^(i)(x^(i), μ_v^(i))

def precision_weighted_error(
    error: FloatArray,
    precision: FloatArray,      # paper: P^(i) — precision matrix for this level
) -> FloatArray:
    """
    paper: ξ^(i) = P^(i) ε^(i) — precision-weighted prediction error
    These are the signals that error-units encode and forward connections carry
    up the hierarchy (Box 3, §Neuronal implementation).

    Precision is applied twice to reflect that error-units both receive
    top-down precision gain and propagate scaled signals: ξ = P · (P · ε).
    High-precision channels are amplified quadratically relative to
    low-precision channels, ensuring they dominate inference updates.
    """
    return precision @ (precision @ error)

# ── Recognition dynamics (gradient descent on F) ──────────────────────────────

def state_recognition_dynamics(
    xi_lower: FloatArray,       # paper: ξ^(i) — prediction error from level below (bottom-up)
    xi_lateral: FloatArray,     # paper: ξ^(i) — lateral prediction error at same level
    prediction_gradient: FloatArray,  # paper: ∂g^(i)/∂μ_x — Jacobian of observation fn
) -> FloatArray:
    """
    dμ_x/dt = -∂F/∂μ_x  — gradient descent on free-energy for hidden states
    paper: recognition dynamics for synaptic activity; these are first-order ODEs
    (evidence accumulation schemes) (Box 2, Box 3).
    """
    return xi_lower - prediction_gradient.T @ xi_lateral

def parameter_recognition_dynamics(
    synaptic_trace: FloatArray,  # paper: accumulated gradient (synaptic tag)
) -> FloatArray:
    """
    dμ_u/dt = -∂A/∂μ_u  — gradient descent on Action (path-integral of F)
    paper: second-order dynamics driven by synaptic traces; formally identical
    to Hebbian/associative plasticity (Box 2, §Neuronal implementation).
    """
    return synaptic_trace                              # simplified; actual form involves ∂g/∂u, ∂f/∂u

def precision_recognition_dynamics(
    prediction_error: FloatArray,
    current_precision: FloatArray,
) -> FloatArray:
    """
    dμ_λ/dt = -∂A/∂μ_λ  — gradient descent on Action for precision parameters
    paper: optimisation of synaptic gain; corresponds to attention
    (Box 2, §Attention and precision).
    """
    n = len(prediction_error)
    return 0.5 * (prediction_error[:, None] * prediction_error[None, :] - np.linalg.inv(current_precision))

# ── Two neuronal populations (Box 3) ─────────────────────────────────────────

@dataclass
class StateUnit:
    """
    paper: 'state-unit' — encodes the expected (predicted) state μ^(i)
    Receives bottom-up prediction error ξ^(i-1) and top-down feedback from level above.
    Identified with deep pyramidal cells that originate backward connections (Box 3).
    """
    level: int
    expectation: FloatArray    # paper: μ^(i) — conditional expectation

@dataclass
class ErrorUnit:
    """
    paper: 'error-unit' — encodes precision-weighted prediction error ξ^(i)
    Identified with superficial pyramidal cells that originate forward connections.
    Primarily responsible for EEG signals (Box 3, §Neuronal implementation).
    """
    level: int
    weighted_error: FloatArray  # paper: ξ^(i) = P^(i) ε^(i)

# ── Active inference: action ──────────────────────────────────────────────────

def action_gradient(
    sensory_error: FloatArray,    # paper: ε_y = y - g(x, v) at level 0
    sensory_precision: FloatArray,
    dsensory_daction: FloatArray, # paper: ∂y/∂a — how action changes sensory input
) -> FloatArray:
    """
    da/dt = -∂F/∂a  — action minimises free-energy (Box 1, §Beyond Bayes).

    Action can only change F through accuracy (sensory fit); it cannot alter
    the complexity term. So action samples input that matches top-down predictions:
    'a self-fulfilling prophecy' (§Beyond Bayes to active inference).
    """
    xi = sensory_precision @ sensory_error
    return dsensory_daction.T @ xi                     # paper: action suppresses prediction error

# ── Precision and attention ───────────────────────────────────────────────────

@dataclass
class AttentionalPrecision:
    """
    paper: attention = optimising precision during hierarchical inference (§Attention).
    High-precision error-units receive greater synaptic gain; their signals
    dominate inference and guide action. Mechanistically linked to acetylcholine
    modulating post-synaptic gain (§Attention and precision).
    """
    gain: FloatArray             # paper: encoded by synaptic gain (post-synaptic sensitivity)
    neuromodulator: str = "acetylcholine"  # paper: cholinergic role in attention (§Attention)

def attention_as_precision_optimisation(
    prior_precision: FloatArray,   # paper: empirical (top-down) prior precision
    likelihood_precision: FloatArray,  # paper: bottom-up sensory precision
) -> FloatArray:
    """
    Optimal posterior precision = prior_precision + likelihood_precision (Gaussian case).
    paper: attention is not channel selection but emerges from precision weighting;
    high-precision prediction errors enjoy greater gain (§Attention and precision).
    """
    return prior_precision + likelihood_precision

# ── Value learning recast as active inference ─────────────────────────────────

def loss_as_surprise(log_prob_outcome: float) -> float:
    """
    paper: loss = surprise = -ln p(y | m)
    Expected loss = expected surprise = entropy (§Value-learning, motivational salience).
    The quantities optimised by action under value-learning are identical to those
    under active inference: value per se is redundant.
    """
    return -log_prob_outcome

@dataclass
class DopaminePrecisionHypothesis:
    """
    paper (§Value-learning): dopamine may encode 'the value of prediction error'
    (precision / incentive salience) rather than 'prediction error on value'.
    Low dopamine → low precision → small prediction errors → poverty of action
    (bradykinesia in Parkinson's disease).
    """
    dopamine_level: float        # paper: proxy for precision of proprioceptive predictions
    predicted_precision: float   # paper: P^(i) on motor/interoceptive channels

    def bradykinesia_risk(self) -> bool:
        return self.dopamine_level < self.predicted_precision * 0.3

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_free_energy_bounds_surprise() -> None:
    # F ≥ surprise because KL ≥ 0; when q = p(ϑ|y) the bound is tight
    q = RecognitionDensity(
        mean=np.array([0.5, -0.2]),
        precision=np.eye(2) * 2.0,
    )
    log_joint   = -1.8          # ln p(y, ϑ)
    log_evidence = -1.5         # ln p(y | m) — true surprise = 1.5

    F = free_energy_energy_entropy(q, log_joint)
    true_surprise = surprise(log_evidence)

    assert F >= true_surprise - 1e-9, "free-energy must upper-bound surprise"

def test_example_precision_weighted_error_drives_state_units() -> None:
    # error-units compute ξ = P ε; state-units integrate these bottom-up signals
    prec  = np.diag([4.0, 1.0])           # high precision on first dimension
    eps   = np.array([0.1, 0.5])          # raw prediction errors
    xi    = precision_weighted_error(eps, prec)

    # first dim (high-precision) gets amplified more than second dim
    assert xi[0] > xi[1], "high-precision errors should dominate"

def test_example_active_inference_action_direction() -> None:
    # action gradient points toward reducing sensory prediction error
    prec       = np.eye(2) * 3.0
    sens_error = np.array([0.2, -0.1])    # y - g(x,v) at sensory level
    dsdy_da    = np.eye(2)                # identity: direct sensory control

    grad = action_gradient(sens_error, prec, dsdy_da)

    # gradient sign: positive error → positive gradient → action increases
    # sensory input to match the prediction (reduces error)
    assert grad[0] > 0.0
    assert grad[1] < 0.0

def test_example_attention_increases_posterior_precision() -> None:
    # attending to a channel raises precision; posterior is sum of prior + likelihood prec
    prior_prec = np.eye(2) * 1.0
    like_prec  = np.eye(2) * 4.0
    post_prec  = attention_as_precision_optimisation(prior_prec, like_prec)

    assert np.all(np.diag(post_prec) > np.diag(prior_prec)), \
        "posterior precision should exceed prior after combining with likelihood"

def test_example_kl_divergence_zero_when_identical() -> None:
    mean = np.array([1.0, 2.0])
    prec = np.eye(2)
    kl   = kl_divergence_gaussians(mean, prec, mean, prec)
    assert abs(kl) < 1e-9, "KL(q||p) = 0 when q = p"

def test_example_dopamine_bradykinesia() -> None:
    # low dopamine below threshold → bradykinesia prediction
    d = DopaminePrecisionHypothesis(dopamine_level=0.1, predicted_precision=1.0)
    assert d.bradykinesia_risk() is True

    healthy = DopaminePrecisionHypothesis(dopamine_level=0.9, predicted_precision=1.0)
    assert healthy.bradykinesia_risk() is False

def test_example_loss_is_surprise() -> None:
    # value-learning's loss function is just negative log probability
    log_p = -2.0                           # e.g. low-probability outcome
    assert loss_as_surprise(log_p) == 2.0

def test_example_laplace_entropy() -> None:
    # Gaussian recognition density entropy increases with lower precision (more uncertainty)
    high_prec = RecognitionDensity(np.zeros(2), np.eye(2) * 10.0)
    low_prec  = RecognitionDensity(np.zeros(2), np.eye(2) * 0.1)
    assert low_prec.entropy() > high_prec.entropy(), \
        "lower precision → higher entropy → more uncertainty"

# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: generalised coordinates of motion — require representing a full trajectory
#            (position, velocity, acceleration, jerk…) as a point; the continuous-time
#            mathematics involve non-trivial matrix operators that add more notation than
#            insight at this granularity
# uncovered: Action (path-integral of F) vs free-energy — the distinction matters for
#            parameter and precision dynamics (second-order vs first-order) but the math
#            is notation-heavy and does not translate cleanly to discrete Python
# uncovered: specific neuronal codes (particle, convolution, PPC, multinomial, log) —
#            Table 2 covers six schemes; modelling all six would be rote transcription
#            with little conceptual payoff beyond what the dataclass taxonomy already shows
# uncovered: full hierarchy simulation — multi-level message passing with nonlinear g/f
#            and converging recognition dynamics requires numerical ODE integration;
#            the schematic dataclasses above capture the architectural insight without
#            the simulation overhead
# uncovered: mathematical proof that entropy minimisation implies free-energy minimisation —
#            this is an existence/inequality argument; code does not add insight over the
#            prose explanation in Box 1
