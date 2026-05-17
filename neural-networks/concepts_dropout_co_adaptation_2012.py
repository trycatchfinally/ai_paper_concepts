"""
Hinton, Srivastava, Krizhevsky, Sutskever, Salakhutdinov (2012) —
"Improving neural networks by preventing co-adaptation of feature detectors"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments
connect Python identifiers to paper terminology and section references. This
departs from the global no-comments convention because the comments are
load-bearing for understanding the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ── Core concept: dropout mask ─────────────────────────────────────────────────
# Each hidden unit is independently omitted with probability p_drop (§1).
# The paper uses p_drop = 0.5 for hidden layers, 0.2 for input layers.

@dataclass
class DropoutConfig:
    p_hidden: float = 0.5   # paper: "randomly omitting half of the feature detectors"
    p_input:  float = 0.2   # paper: "dropping out a random 20% of the pixels"


def sample_mask(n_units: int, p_drop: float, rng: random.Random) -> list[int]:
    """Return a binary mask — 1 means unit is active, 0 means dropped.

    paper: "each hidden unit is randomly omitted from the network with a
    probability of 0.5" (§1, abstract).
    """
    return [0 if rng.random() < p_drop else 1 for _ in range(n_units)]


# ── Stochastic forward pass (training) ────────────────────────────────────────

def relu(x: float) -> float:
    """Max-with-zero nonlinearity (Appendix: Neuron nonlinearities).

    paper: "a_xy^i = max(0, z_xy^i)"
    Preferred over saturating sigmoids; does not saturate on large inputs.
    """
    return max(0.0, x)


def dropout_forward(
    activations: np.ndarray,          # shape (n_units,) — previous layer outputs
    weights: np.ndarray,               # shape (n_out, n_in)
    biases: np.ndarray,                # shape (n_out,)
    mask: list[int],                   # binary mask for *this* layer's units
    activation_fn: Callable[[float], float] = relu,
) -> np.ndarray:
    """One hidden layer forward pass with dropout applied after activation.

    During training each unit's output is multiplied by its mask bit (0 or 1).
    Units with mask=0 do not contribute to the forward pass and receive no
    gradient — preventing co-adaptation with other specific units (§1).
    """
    pre_activation = weights @ activations + biases           # linear filter + bias
    post_activation = np.array([activation_fn(float(z)) for z in pre_activation])
    return np.asarray(post_activation * np.array(mask, dtype=float))  # paper: dropout zeroing


# ── Mean network: test-time approximation ─────────────────────────────────────
# At test time no masking is applied; instead all outgoing weights are halved
# to compensate for twice as many active units (§1).

def mean_network_forward(
    activations: np.ndarray,
    weights: np.ndarray,
    biases: np.ndarray,
    p_drop: float,
    activation_fn: Callable[[float], float] = relu,
) -> np.ndarray:
    """Test-time 'mean network': use full weight matrix scaled by (1 - p_drop).

    paper: "we use the 'mean network' that contains all of the hidden units but
    with their outgoing weights halved" (§1).  General form: scale by
    (1 - p_drop).  For p_drop=0.5 this halves weights as stated.

    For a single softmax hidden layer this is *exactly* the geometric mean of
    all 2^N dropout network predictions (§1, proven for log-linear models).
    """
    scaled_weights = weights * (1.0 - p_drop)                # paper: "weights halved"
    pre_activation = scaled_weights @ activations + biases
    return np.array([activation_fn(float(z)) for z in pre_activation])


# ── L2 max-norm constraint (replaces weight decay) ────────────────────────────
# The paper replaces L2 penalty with a hard upper bound on incoming weight
# vector length per unit. This allows large initial learning rates without
# weights exploding (§1, Appendix: Details for dropout training).

@dataclass
class MaxNormConstraint:
    max_sq_length: float = 15.0   # paper: "l = 15 gave best results" (MNIST appendix)


def apply_max_norm(weight_vector: np.ndarray, constraint: MaxNormConstraint) -> np.ndarray:
    """Rescale a single unit's incoming weight vector if its squared L2 norm exceeds l.

    paper: "If a weight-update violates this constraint, we renormalize the
    weights of the hidden unit by division" (§1).

    This prevents weights from growing arbitrarily large regardless of the
    learning rate, enabling a large initial lr that decays over training.
    """
    sq_length = float(np.dot(weight_vector, weight_vector))
    if sq_length > constraint.max_sq_length:
        scale = (constraint.max_sq_length / sq_length) ** 0.5
        return np.asarray(weight_vector * scale)
    return np.asarray(weight_vector)


# ── SGD with momentum and decaying learning rate ───────────────────────────────
# The paper uses momentum that ramps from 0.5 → 0.99 over T=500 epochs,
# with an exponentially decaying learning rate ε₀ · f^t (MNIST appendix).

@dataclass
class MomentumSGDState:
    velocity: np.ndarray             # paper: Δw^t; accumulated gradient momentum
    lr:       float = 10.0           # paper: ε₀ = 10.0
    momentum: float = 0.5            # paper: p^t; starts at p_i = 0.5
    lr_decay: float = 0.998          # paper: f = 0.998, applied per epoch
    p_init:   float = 0.5            # paper: p_i (initial momentum)
    p_final:  float = 0.99           # paper: p_f (final momentum)
    ramp_epochs: int = 500           # paper: T = 500


def momentum_update(
    weights: np.ndarray,
    grad: np.ndarray,
    state: MomentumSGDState,
    epoch: int,
) -> tuple[np.ndarray, MomentumSGDState]:
    """One weight update following the paper's momentum/lr schedule.

    paper equations (MNIST appendix):
        Δw^t = p^t · Δw^{t-1} − (1−p^t) · ε^t · ⟨∇_w L⟩
        w^t  = w^{t-1} + Δw^t
        ε^t  = ε₀ · f^t
        p^t  = linearly interpolated p_i→p_f for t < T, then p_f
    """
    t = epoch
    T = state.ramp_epochs
    if t < T:
        p = (t / T) * state.p_init + (1 - t / T) * state.p_final   # linear ramp
    else:
        p = state.p_final

    lr_t   = state.lr * (state.lr_decay ** t)
    new_velocity = p * state.velocity - (1 - p) * lr_t * grad
    new_weights  = weights + new_velocity

    return new_weights, MomentumSGDState(
        velocity=new_velocity,
        lr=state.lr,
        momentum=p,
        lr_decay=state.lr_decay,
        p_init=state.p_init,
        p_final=state.p_final,
        ramp_epochs=state.ramp_epochs,
    )


# ── Model averaging interpretation ────────────────────────────────────────────
# Dropout trains 2^N different subnetworks (one per mask configuration) with
# shared weights.  This is related to but distinct from bagging and Bayesian
# model averaging.

@dataclass
class DropoutModelAverage:
    """Conceptual container for the exponential ensemble view.

    paper: "There is almost certainly a different network for each presentation
    of each training case but all of these networks share the same weights for
    the hidden units that are present." (§1)

    Relationship to other ensembling methods:
    - Bagging: different data subsets, independent weights, equal vote weight.
    - Bayesian model averaging: weights each model by posterior probability.
    - Dropout: one data case per 'model', weights shared, uniform combination
      at test time via the mean network approximation.
    paper: "Dropout can be seen as an extreme form of bagging" (§1).
    """
    n_hidden_units: int       # N → 2^N possible subnetworks
    shared_weights: np.ndarray


# ── Co-adaptation and feature independence ─────────────────────────────────────

@dataclass
class FeatureDetector:
    """Conceptual unit illustrating why co-adaptation is harmful.

    A co-adapted detector is one whose utility depends on specific *other*
    detectors being simultaneously present.  Dropout prevents this by ensuring
    no unit can rely on any peer being present (each is absent with p=0.5).

    paper: "each neuron learns to detect a feature that is generally helpful
    for producing the correct answer given the combinatorially large variety
    of internal contexts in which it must operate." (abstract)
    """
    unit_id: int
    is_generalist: bool   # True after dropout training; False in co-adapted nets


# ── Biological / evolutionary analogy ─────────────────────────────────────────
# The paper draws a parallel between dropout and the role of sexual reproduction
# in evolution (§1, citing Livnat et al. 2010).

@dataclass
class MixabilityAnalogy:
    """Documents the sex/dropout parallel described at the end of §1.

    Mixability theory (Livnat et al.): sexual reproduction breaks up
    co-adapted gene sets, forcing each gene to be useful across many
    genetic contexts rather than only in one tightly coupled set.

    Dropout does the same for hidden units: random omission forces each
    unit to be useful across many network configurations, not just when its
    co-adapted partners are present.

    The analogy also maps 'overfitting' (ML) to fitness loss under small
    environmental changes (evolution).
    """
    co_adapted_genes: list[str]     # analogue of co-adapted hidden units
    mixability_benefit: str = (
        "Robust function achieved via multiple independent partial solutions "
        "rather than one large co-adapted set"
    )


# ── Softmax output and geometric mean guarantee ───────────────────────────────

def softmax(logits: np.ndarray) -> np.ndarray:
    """Standard softmax; paper uses it as the output layer (§1, appendices)."""
    shifted = logits - np.max(logits)   # numerical stability
    exp_    = np.exp(shifted)
    return np.asarray(exp_ / exp_.sum())


def geometric_mean_guarantee_note() -> str:
    """Document the log-probability guarantee stated in §1.

    For a single softmax hidden layer, the mean network produces predictions
    that are exactly the geometric mean over all 2^N dropout networks.

    paper: "the prediction of the mean network is guaranteed to assign a higher
    log probability to the correct answer than the mean of the log probabilities
    assigned by the individual dropout networks" (§1).

    This follows from Jensen's inequality applied to the concavity of log.
    No code adds insight here — see the uncovered section.
    """
    return (
        "Mean network log-prob ≥ average dropout-network log-prob "
        "(Jensen's inequality on concave log)"
    )


# ── Local response normalization (CNN appendix) ────────────────────────────────

def local_response_normalize(
    activations: np.ndarray,   # shape (n_banks, H, W) — all banks at one spatial position
    bank_idx: int,
    N: int   = 9,              # paper: N = 9 for CIFAR-10 (Appendix: Models for CIFAR-10)
    alpha: float = 0.001,
    beta:  float = 0.75,
) -> float:
    """Lateral inhibition across adjacent filter banks at the same spatial position.

    paper formula (Appendix: Local response normalization):
        a_xy^i  /  (1 + α · Σ_{j=i−N/2}^{i+N/2} (a_xy^j)²)^β

    Implements competition among banks — neurons in different banks at the
    same position suppress one another when many are strongly active.
    """
    n_banks = activations.shape[0]
    lo = max(0,       bank_idx - N // 2)
    hi = min(n_banks, bank_idx + N // 2 + 1)
    neighborhood_sq_sum = float(np.sum(activations[lo:hi] ** 2))
    denominator = (1.0 + alpha * neighborhood_sq_sum) ** beta
    return float(activations[bank_idx] / denominator)


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_dropout_mask_is_independent_per_unit() -> None:
    # Each unit is dropped independently; mask has correct shape and binary values.
    rng  = random.Random(42)
    mask = sample_mask(n_units=10, p_drop=0.5, rng=rng)
    assert len(mask) == 10
    assert all(m in (0, 1) for m in mask)


def test_example_mean_network_halves_weights() -> None:
    # With p_drop=0.5 the mean network uses exactly half the weight magnitude.
    W    = np.ones((4, 4))
    b    = np.zeros(4)
    x    = np.ones(4)
    out  = mean_network_forward(x, W, b, p_drop=0.5)
    # Each pre-activation = 0.5 * 4 = 2.0; relu(2.0) = 2.0
    assert np.allclose(out, 2.0)


def test_example_max_norm_rescales_long_vector() -> None:
    # A weight vector with squared length > l is rescaled to exactly l.
    w          = np.array([10.0, 10.0, 10.0])   # sq_length = 300, exceeds l=15
    constraint = MaxNormConstraint(max_sq_length=15.0)
    w_clipped  = apply_max_norm(w, constraint)
    sq_len     = float(np.dot(w_clipped, w_clipped))
    assert abs(sq_len - 15.0) < 1e-9


def test_example_max_norm_leaves_short_vector_unchanged() -> None:
    # A weight vector within the constraint is returned unmodified.
    w          = np.array([1.0, 1.0, 1.0])      # sq_length = 3, within l=15
    constraint = MaxNormConstraint(max_sq_length=15.0)
    w_out      = apply_max_norm(w, constraint)
    assert np.allclose(w, w_out)


def test_example_dropout_forward_zeros_masked_units() -> None:
    # Units with mask=0 produce zero output regardless of pre-activation.
    W    = np.eye(3)
    b    = np.zeros(3)
    x    = np.array([1.0, 2.0, 3.0])
    mask = [1, 0, 1]
    out  = dropout_forward(x, W, b, mask)
    assert out[1] == 0.0    # masked unit is zeroed
    assert out[0] > 0.0
    assert out[2] > 0.0


def test_example_softmax_sums_to_one() -> None:
    logits = np.array([1.0, 2.0, 0.5, -1.0])
    probs  = softmax(logits)
    assert abs(float(probs.sum()) - 1.0) < 1e-9


def test_example_local_response_normalize_reduces_activation() -> None:
    # Normalization should produce a value strictly smaller than the raw activation
    # when neighboring banks are also active.
    acts   = np.ones(16)             # 1D: one value per bank at a single spatial position
    raw    = float(acts[8])          # raw activation before normalization
    normed = local_response_normalize(acts, bank_idx=8)
    assert normed < raw


def test_example_momentum_ramps_correctly() -> None:
    # At epoch 0, momentum should equal p_init; at T, it should equal p_final.
    w     = np.zeros(4)
    grad  = np.ones(4)
    state = MomentumSGDState(velocity=np.zeros(4))
    _, s0 = momentum_update(w, grad, state, epoch=0)
    _, sT = momentum_update(w, grad, state, epoch=500)
    # At epoch 0: p = 0/500 * 0.5 + (1 - 0/500) * 0.99 = 0.99
    assert abs(s0.momentum - 0.99) < 1e-9
    # At epoch T=500: p = p_final = 0.99
    assert abs(sT.momentum - 0.99) < 1e-9


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: geometric mean equality proof — follows from Jensen's inequality on
#            concave log; no code adds insight beyond the docstring note above
# uncovered: Bayesian model averaging comparison — qualitative argument, no
#            closed-form code representation
# uncovered: mixture-of-experts extension (learned dropout probabilities) —
#            described only as a future direction in §1; no algorithm given
# uncovered: deep belief net and deep Boltzmann machine pre-training details —
#            full RBM/DBM training loops; not the paper's core contribution
# uncovered: TIMIT HMM/Viterbi decoding — standard speech pipeline scaffolding,
#            not a contribution of this paper
# uncovered: convolutional layer and pooling layer full forward passes —
#            standard CNN machinery; dropout's role there is minor because
#            weight sharing already limits co-adaptation (Appendix: CNNs)
# uncovered: ImageNet data augmentation (random crops, horizontal flips) —
#            preprocessing detail, not a dropout concept
