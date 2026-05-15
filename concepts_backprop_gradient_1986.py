"""
Rumelhart, Hinton & Williams (1986) — "Learning Representations by Back-Propagating Errors"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import NamedTuple


# ── Forward Pass ──────────────────────────────────────────────────────────────

def net_input(weights: list[float], inputs: list[float]) -> float:
    """
    x_j = Σ_i y_i * w_{ji}   — paper eq. (1)

    Total input to unit j: linear combination of upstream outputs and weights.
    Bias is handled by adding a unit whose output is always 1.
    """
    return sum(w * y for w, y in zip(weights, inputs))


def sigmoid(x: float) -> float:
    """
    y_j = 1 / (1 + exp(-x_j))   — paper eq. (2)

    Non-linear squashing function applied to net input. Any function with a
    bounded derivative suffices; the sigmoid's derivative y(1-y) is especially
    convenient for the backward pass.
    """
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class LayeredNetwork:
    """
    Feed-forward layered network (paper §1).

    Layers are ordered bottom-to-top: index 0 = input, -1 = output.
    Connections can skip intermediate layers; connections from higher to lower
    layers are forbidden. One weight matrix per pair of connected layers.
    """
    layer_sizes: list[int]
    weights: list[list[list[float]]]   # weights[l][j][i]: weight to unit j in layer l+1 from i in layer l
    outputs: list[list[float]] = field(default_factory=list)   # y values per layer


def forward_pass(net: LayeredNetwork, x: list[float]) -> list[float]:
    """
    Set input layer, then propagate upward layer by layer (paper §1).

    All units within a layer update in parallel; layers update sequentially
    bottom to top. Returns output layer activations.
    """
    net.outputs = [x]
    for l, w_matrix in enumerate(net.weights):
        prev = net.outputs[l]
        layer_out = [sigmoid(net_input(w_matrix[j], prev)) for j in range(len(w_matrix))]
        net.outputs.append(layer_out)
    return net.outputs[-1]


# ── Error Measure ─────────────────────────────────────────────────────────────

def total_error(actual: list[float], desired: list[float]) -> float:
    """
    E = ½ Σ_{c,j} (y_{j,c} - d_{j,c})²   — paper eq. (3)

    Squared-error summed over output units j and all training cases c.
    The ½ factor makes the gradient formula cleaner: ∂E/∂y_j = y_j - d_j.
    """
    return 0.5 * sum((y - d) ** 2 for y, d in zip(actual, desired))


# ── Backward Pass (Backpropagation) ──────────────────────────────────────────

def output_delta(y_j: float, d_j: float) -> float:
    """
    δ_j = ∂E/∂x_j = (y_j - d_j) * y_j*(1 - y_j)

    Paper eqs. (4) and (5): chain rule applied at the output layer.
    ∂E/∂y_j = y_j - d_j  (eq. 4);  ∂y_j/∂x_j = y_j(1-y_j) for sigmoid (eq. 5).
    """
    return (y_j - d_j) * y_j * (1.0 - y_j)


def hidden_delta(
    y_i: float,
    downstream_deltas: list[float],
    weights_from_i: list[float],
) -> float:
    """
    δ_i = ∂E/∂x_i = y_i*(1-y_i) * Σ_j (δ_j * w_{ji})

    Paper eq. (7): error signal for hidden unit i, accumulated from all units j
    it connects to. This is the 'backward pass' — propagating ∂E/∂y upstream
    layer by layer, mirroring the forward pass direction.
    """
    upstream_error = sum(d * w for d, w in zip(downstream_deltas, weights_from_i))
    return y_i * (1.0 - y_i) * upstream_error


# ── Weight Update ─────────────────────────────────────────────────────────────

def weight_gradient(delta_j: float, y_i: float) -> float:
    """
    ∂E/∂w_{ji} = δ_j * y_i   — paper eq. (6)

    Gradient of the error with respect to weight w_{ji}: product of the upstream
    unit's output and the downstream unit's delta. Computed locally at the synapse.
    """
    return delta_j * y_i


class HyperParams(NamedTuple):
    """
    Learning hyperparameters for the momentum update rule (paper eq. 9).

    epsilon: learning rate (ε) — scales gradient steps
    alpha:   momentum coefficient (α) — exponential decay factor on previous
             velocity; 0 = pure gradient descent, 1 = full momentum
    """
    epsilon: float = 0.1   # paper: ε
    alpha: float = 0.9     # paper: α


def gradient_descent_update(
    w: float,
    grad: float,
    hp: HyperParams,
) -> float:
    """
    Δw = -ε ∂E/∂w   — paper eq. (8)

    Simple gradient descent: move weight in the direction that reduces E.
    """
    return w - hp.epsilon * grad


def momentum_update(
    w: float,
    grad: float,
    prev_delta: float,
    hp: HyperParams,
) -> tuple[float, float]:
    """
    Δw(t) = -ε ∂E/∂w(t) + α Δw(t-1)   — paper eq. (9)

    Momentum method: accumulate velocity in weight space. Current gradient adjusts
    velocity; α determines how much earlier gradients persist. Returns (new_w, new_delta).
    """
    delta = -hp.epsilon * grad + hp.alpha * prev_delta
    return w + delta, delta


# ── Hidden Unit Representations ──────────────────────────────────────────────

class HiddenRepresentation(NamedTuple):
    """
    Internal representation learned by hidden units (paper §"Hidden units").

    Hidden units are not part of the input or output; their 'desired states' are
    not specified by the task — the algorithm must determine what they should represent.
    The paper's key claim: gradient descent in weight space causes hidden units to
    develop useful features (e.g. symmetry detectors, family-tree encodings).
    """
    unit_index: int
    activation: float        # y_i: real-valued output in (0, 1)
    receptive_field: list[float]   # weights from all lower-layer units


# ── Recurrent / Iterative Equivalence ────────────────────────────────────────

class UnrolledRecurrent(NamedTuple):
    """
    Equivalence between layered and synchronous iterative networks (paper Fig. 5).

    A recurrent net run for T time-steps is equivalent to a T-layer feedforward net
    with tied weights: each time-step maps to a layer. Backprop through the layered
    version gives a learning rule for recurrent weights, with two complications:
    (1) activations must be stored across all time-steps for the backward pass;
    (2) corresponding weights across layers must be averaged.
    """
    n_time_steps: int          # T — unrolling depth
    weights_per_step: list[list[list[float]]]   # one weight matrix per time-step (tied)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_forward_pass() -> None:
    # single hidden layer network, forward pass produces output in (0,1)
    from dataclasses import replace  # noqa: PLC0415
    net = LayeredNetwork(
        layer_sizes=[2, 2, 1],
        weights=[
            [[0.5, -0.5], [0.5, 0.5]],   # layer 0 → layer 1
            [[1.0, -1.0]],                # layer 1 → layer 2
        ],
    )
    out = forward_pass(net, [1.0, 0.0])
    assert len(out) == 1
    assert 0.0 < out[0] < 1.0


def test_example_output_delta_sign() -> None:
    # output delta should be positive when actual > desired
    y, d = 0.8, 0.2
    delta = output_delta(y, d)
    assert delta > 0.0


def test_example_momentum_accumulates() -> None:
    # with nonzero alpha, second update should have larger magnitude than first
    hp = HyperParams(epsilon=0.1, alpha=0.9)
    w0 = 0.5
    w1, dw1 = momentum_update(w0, grad=1.0, prev_delta=0.0, hp=hp)
    w2, dw2 = momentum_update(w1, grad=1.0, prev_delta=dw1, hp=hp)
    assert abs(dw2) > abs(dw1)


def test_example_total_error_zero() -> None:
    # error is zero when actual == desired
    assert total_error([0.5, 0.8], [0.5, 0.8]) == 0.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: symmetry-detection network (Fig. 1) — paper's demonstration task;
#            training procedure not the conceptual contribution
# uncovered: family-tree relational embedding (Figs. 2–4) — domain-specific
#            training setup; the code above already covers the mechanism
# uncovered: formal proof that hidden units are required for XOR / symmetry —
#            cited from Minsky & Papert; proof is mathematical, not code
# uncovered: second-order (Newton) methods — mentioned as faster alternatives
#            but not used; noting their existence is sufficient
