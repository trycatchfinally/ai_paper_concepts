"""
Brito & Gerstner (2016) — "Nonlinear Hebbian learning as a unifying principle
in receptive field formation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass
from typing import Callable


# ── Core Learning Rule ────────────────────────────────────────────────────────

# paper: "effective Hebbian nonlinearity" f := h ∘ g
# f is the composition of the plasticity function h with the neuron's f-I curve g
EffectiveNonlinearity = Callable[[float], float]


def hebbian_weight_update(
    weights: list[float],
    inputs: list[float],       # paper: x — pre-synaptic activities
    f: EffectiveNonlinearity,  # paper: f = h ∘ g
) -> list[float]:
    """
    Δw ∝ x · f(w^T x)   — paper eq. (fgh), §Results "The effective Hebbian nonlinearity"

    Unifying learning equation: weight change is proportional to the pre-synaptic
    input scaled by the effective nonlinearity applied to the net input. All models
    studied (BCM, sparse coding, ICA, STDP) are shown to be special cases of this.
    """
    net_in = sum(w * x for w, x in zip(weights, inputs))
    scale = f(net_in)
    return [x_i * scale for x_i in inputs]


# ── Neuron Models (f-I curves, g) ─────────────────────────────────────────────

def sigmoid_fi_curve(u: float) -> float:
    """g(u) = 1/(1+exp(-u)) — sigmoidal f-I curve used in BCM model."""
    return 1.0 / (1.0 + math.exp(-u))


def linear_rectifier_fi_curve(u: float, slope: float = 143.0, threshold: float = 0.08) -> float:
    """
    g(u) = a*(u - θ)_+   — piece-wise linear approximation to GIF neuron f-I curve
    (§Results, Fig. 1b; slope a=143 Hz/nA, threshold θ=0.08 nA).
    Generalised integrate-and-fire (GIF) model fit to pyramidal neuron data.
    """
    return slope * max(0.0, u - threshold)


# ── Plasticity Functions (h) ──────────────────────────────────────────────────

def bcm_plasticity(y: float, theta: float) -> float:
    """
    h(y) = y*(y - θ)   — Bienenstock-Cooper-Munro (BCM) plasticity function
    (§Results "The effective Hebbian nonlinearity").

    LTD when y < θ (synaptic depression), LTP when y > θ (potentiation).
    The sliding threshold θ is the BCM model's metaplasticity mechanism.
    """
    return y * (y - theta)


def triplet_stdp_plasticity(y: float, b: float = 22.1) -> float:
    """
    h(y) = y² - b*y   — rate version of triplet spike-timing-dependent plasticity
    (§Results; LTD factor b=22.1 Hz from fit to visual cortex data).

    Triplet STDP: LTP depends on two post-synaptic spikes (quadratic in rate),
    LTD is linear. Similar shape to BCM.
    """
    return y * y - b * y


def linear_stdp_plasticity(y: float) -> float:
    """
    h(y) = y   — linear (pair-based) STDP; standard Hebb rule
    (§Results, Fig. winners(a)). Effective nonlinearity then equals g alone.
    """
    return y


# ── Effective Nonlinearity Compositions ──────────────────────────────────────

def compose_fi_and_plasticity(
    fi_curve: Callable[[float], float],
    plasticity_fn: Callable[[float], float],
) -> EffectiveNonlinearity:
    """
    f = h ∘ g  — effective Hebbian nonlinearity (paper §Results, eq. fgh).

    The learning dynamics are entirely characterised by this composite function
    and the statistics of the input x.
    """
    def f(u: float) -> float:
        return plasticity_fn(fi_curve(u))
    return f


@dataclass
class EffectiveNonlinearityParams:
    """
    Quadratic rectifier approximation to f = h_triplet ∘ g_GIF
    (§Results, Fig. 1d).

    LTD threshold θ₁ = θ (GIF threshold);
    LTP threshold θ₂ = θ + b/a  (interaction of GIF slope and STDP LTD factor).
    Only the ratio b/a matters for the learning dynamics — the individual values are
    redundant (§Results "The effective Hebbian nonlinearity").
    """
    ltp_threshold: float   # paper: θ₂ = θ + b/a
    ltd_threshold: float   # paper: θ₁ = θ (same as GIF threshold)


def quadratic_rectifier(u: float, params: EffectiveNonlinearityParams) -> float:
    """Piecewise approximation: LTD below θ₁, quadratic LTP above θ₂."""
    if u < params.ltd_threshold:
        return 0.0
    elif u < params.ltp_threshold:
        return -(u - params.ltd_threshold)   # LTD region
    else:
        return (u - params.ltp_threshold) ** 2   # LTP region


# ── Sparse Coding as Nonlinear Hebbian Learning ───────────────────────────────

def sparse_coding_nonlinearity(u: float, lam: float = 1.0) -> float:
    """
    Soft-threshold (L1) activation for sparse coding.

    §Results "Sparse coding as nonlinear Hebbian learning": the sparse coding
    model (Olshausen & Field 1996) can be recast as nonlinear Hebbian learning
    with a threshold-like f-I curve determined by the choice of sparsity constraint
    (Cauchy, L0, or L1). The L1 (LASSO) constraint gives a soft-threshold rectifier.
    """
    return max(0.0, abs(u) - lam) * (1.0 if u >= 0.0 else -1.0)


# ── ICA as Nonlinear Hebbian Learning ────────────────────────────────────────

def ica_nonlinearity(u: float) -> float:
    """
    f(u) = tanh(u) — effective nonlinearity for independent component analysis (ICA)
    with logistic source distribution (Bell & Sejnowski 1997).

    §Results: ICA is also a special case of nonlinear Hebbian learning; the
    particular nonlinearity used encodes an assumption about the source distribution.
    """
    return math.tanh(u)


# ── Projection Pursuit Connection ────────────────────────────────────────────

def projection_pursuit_criterion(
    weights: list[float],
    data: list[list[float]],
    f: EffectiveNonlinearity,
) -> float:
    """
    Objective value for projection pursuit (Friedman 1987).

    §Introduction: nonlinear Hebbian learning is equivalent to projection pursuit —
    finding projections of the data with non-Gaussian (non-trivial) statistical
    structure. This links receptive field development to a global optimality principle.
    """
    projections = [sum(w * x for w, x in zip(weights, sample)) for sample in data]
    return sum(f(p) for p in projections)


# ── Receptive Field Prediction ────────────────────────────────────────────────

@dataclass
class ReceptiveFieldModel:
    """
    A single downstream neuron with a learned weight vector (receptive field).

    Paper's central empirical result: for natural images, the effective nonlinearity f
    and input statistics together strongly constrain the learned receptive fields, but
    different choices of f lead to similar orientation-selective Gabor-like shapes.
    The input statistics dominate over the specific nonlinearity used.
    """
    weights: list[float]              # w — feed-forward synaptic weights
    nonlinearity: EffectiveNonlinearity
    learning_rate: float = 0.001


def update_receptive_field(
    model: ReceptiveFieldModel,
    inputs: list[float],
) -> None:
    """One online Hebbian update step, with weight normalisation (prevent divergence)."""
    delta_w = hebbian_weight_update(model.weights, inputs, model.nonlinearity)
    for i in range(len(model.weights)):
        model.weights[i] += model.learning_rate * delta_w[i]
    # weight normalisation — paper: weights confined to unit sphere to prevent
    # runaway growth; BCM's sliding threshold serves the same purpose
    norm = math.sqrt(sum(w * w for w in model.weights)) + 1e-12
    model.weights = [w / norm for w in model.weights]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_hebbian_update_direction() -> None:
    # weight change should be proportional to input when f returns positive value
    weights = [0.1, 0.2]
    inputs  = [1.0, 0.5]
    f: EffectiveNonlinearity = lambda u: u  # linear identity for test
    dw = hebbian_weight_update(weights, inputs, f)
    net_in = 0.1 * 1.0 + 0.2 * 0.5
    assert abs(dw[0] - inputs[0] * net_in) < 1e-9


def test_example_bcm_threshold() -> None:
    # BCM plasticity is negative (LTD) below threshold, positive (LTP) above
    theta = 0.5
    assert bcm_plasticity(0.2, theta) < 0.0
    assert bcm_plasticity(0.8, theta) > 0.0


def test_example_effective_nonlinearity_composition() -> None:
    # composed f should equal h(g(u)) for arbitrary u
    f = compose_fi_and_plasticity(sigmoid_fi_curve, lambda y: y * y)
    u = 1.0
    expected = sigmoid_fi_curve(u) ** 2
    assert abs(f(u) - expected) < 1e-9


def test_example_receptive_field_normalised() -> None:
    # after update, weights should remain on unit sphere
    import math as _math  # noqa: PLC0415
    model = ReceptiveFieldModel(weights=[0.6, 0.8], nonlinearity=sigmoid_fi_curve)
    update_receptive_field(model, [1.0, 0.0])
    norm = _math.sqrt(sum(w * w for w in model.weights))
    assert abs(norm - 1.0) < 1e-6


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: lateral inhibition / competitive learning network — required for
#            multi-neuron sparse coding; modelling it adds boilerplate without
#            illuminating the core principle
# uncovered: auditory and V2 receptive field simulations — empirical validation;
#            same nonlinear Hebbian equations apply, different input statistics
# uncovered: metaplasticity (sliding BCM threshold) — mentioned as regulating
#            the LTP threshold; the BCM stub captures the idea qualitatively
# uncovered: mathematical proof of projection-pursuit equivalence — algebraic
#            manipulation; code doesn't add insight
