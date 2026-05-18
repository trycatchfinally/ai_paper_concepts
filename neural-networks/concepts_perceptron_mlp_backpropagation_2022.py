"""
Du et al. (2022) — "Perceptron: Learning, Generalization, Model Selection,
Fault Tolerance, and Role in the Deep Learning Era"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


# ---------------------------------------------------------------------------
# Activation functions (§2.1)
# ---------------------------------------------------------------------------

def hard_limiter(a: float) -> float:
    """Threshold / step function — original McCulloch-Pitts neuron (eq. 3)."""
    return 1.0 if a >= 0 else -1.0


def logistic(a: float, beta: float = 1.0) -> float:
    """Sigmoid activation (eq. 4); monotonically increasing into (0, 1)."""
    return 1.0 / (1.0 + math.exp(-beta * a))


def tanh_activation(a: float, beta: float = 1.0) -> float:
    """Hyperbolic tangent activation (eq. 5); maps into (-1, 1)."""
    return math.tanh(beta * a)


# ---------------------------------------------------------------------------
# Single-layer perceptron — §3
# ---------------------------------------------------------------------------

@dataclass
class Perceptron:
    """Single-neuron perceptron (§3.1, Fig. 1).

    Separates two classes with a hyperplane:  w^T x + θ = 0  (eq. 11).
    """
    n_inputs: int
    weights: np.ndarray = field(default_factory=lambda: np.array([]))  # w
    bias: float = 0.0                                                    # θ

    def __post_init__(self) -> None:
        if self.weights.size == 0:
            rng = np.random.default_rng(42)
            self.weights = rng.standard_normal(self.n_inputs)

    def net_input(self, x: np.ndarray) -> float:
        """eq. 2: net = w^T x + θ"""
        return float(np.dot(self.weights, x)) + self.bias

    def predict(self, x: np.ndarray) -> float:
        """Hard-limiter output: +1 if net ≥ 0, -1 otherwise (eq. 3)."""
        return hard_limiter(self.net_input(x))


# ---------------------------------------------------------------------------
# Perceptron learning algorithm — §3.2 (eq. 15–18)
# ---------------------------------------------------------------------------

def perceptron_learn(
    perceptron: Perceptron,
    X: np.ndarray,      # shape (N, J1)
    y: np.ndarray,      # shape (N,) with values in {+1, -1}
    eta: float = 0.5,   # learning rate (§3.2: "usually set to 0.5")
    max_cycles: int = 200,
) -> int:
    """Rosenblatt perceptron learning rule (eq. 18).

    Convergence theorem (§3.2): if data are linearly separable, the algorithm
    finds a separating hyperplane in finite time.
    Returns number of cycles completed before convergence (or max_cycles).
    """
    N, J1 = X.shape
    for cycle in range(max_cycles):
        errors_this_cycle = 0
        for t in range(N):
            xt = X[t]
            yt = y[t]
            ot = perceptron.predict(xt)          # current output (eq. 16)
            et = yt - ot                          # error (eq. 17)
            if et != 0:
                perceptron.weights += eta * xt * et   # eq. 18
                perceptron.bias    += eta * et
                errors_this_cycle += 1
        if errors_this_cycle == 0:
            return cycle + 1   # converged
    return max_cycles           # did not converge (linearly inseparable)


def test_example_perceptron_and_gate() -> None:
    """AND is linearly separable; perceptron should converge."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([-1, -1, -1, 1], dtype=float)   # only (1,1) → +1

    p = Perceptron(n_inputs=2)
    cycles = perceptron_learn(p, X, y, max_cycles=500)
    assert cycles < 500   # converged

    # verify all predictions
    for i in range(len(X)):
        assert p.predict(X[i]) == y[i]


# ---------------------------------------------------------------------------
# LMS / Widrow-Hoff delta rule — §3.3 (eq. 19)
# ---------------------------------------------------------------------------

def lms_learn(
    weights: np.ndarray,    # shape (J1,)
    bias: float,
    X: np.ndarray,          # shape (N, J1)
    y: np.ndarray,          # shape (N,)
    eta: float = 0.01,
    max_cycles: int = 300,
) -> tuple[np.ndarray, float]:
    """Widrow-Hoff (Adaline) delta rule for linear regression / classification (eq. 19-21).

    Uses continuous (linear) net input for error computation; applies threshold
    at inference time to produce binary output.
    """
    w = weights.copy()
    b = bias
    for _ in range(max_cycles):
        for t in range(len(X)):
            xt = X[t]
            net = float(np.dot(w, xt)) + b   # linear net input
            et = y[t] - net                   # continuous error (eq. 19)
            w += eta * xt * et
            b += eta * et
    return w, b


def test_example_lms_linear_regression() -> None:
    """LMS minimises MSE for linear regression (§3.3)."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 2))
    true_w = np.array([2.0, -1.0])
    y = X @ true_w + 0.5 + rng.standard_normal(50) * 0.1

    w0 = np.zeros(2)
    w_hat, b_hat = lms_learn(w0, 0.0, X, y, eta=0.005, max_cycles=500)
    # Learned weights should be close to true values
    assert abs(w_hat[0] - true_w[0]) < 0.5
    assert abs(w_hat[1] - true_w[1]) < 0.5


# ---------------------------------------------------------------------------
# Multilayer perceptron (MLP) — §4 (Fig. 3, eq. 22–25)
# ---------------------------------------------------------------------------

ActivationFn = Callable[[float], float]


@dataclass
class Layer:
    """One layer in an MLP.  Weights W: shape (J_{m-1}, J_m), bias θ: shape (J_m,)."""
    W: np.ndarray    # weight matrix from previous layer; shape (in_size, out_size)
    theta: np.ndarray   # bias vector; shape (out_size,)
    activation: ActivationFn

    def forward(self, o_prev: np.ndarray) -> np.ndarray:
        """eq. 24–25: net^(m) = W^(m-1) o^(m-1) + θ^(m);  o^(m) = φ(net^(m))."""
        net = o_prev @ self.W + self.theta
        return np.array([self.activation(float(v)) for v in net])


@dataclass
class MLP:
    """Feedforward multilayer perceptron (§4.1, Fig. 3).

    Universal approximation: a three-layer MLP with continuous sigmoidal
    activations can approximate any continuous multivariate function (§4.2).
    """
    layers: list[Layer]

    def forward(self, x: np.ndarray) -> np.ndarray:
        """eq. 22: input is o^(1); propagate forward through all layers (eq. 23–25)."""
        o = x
        for layer in self.layers:
            o = layer.forward(o)
        return o


def _make_sigmoid_layer(in_size: int, out_size: int, rng: np.random.Generator) -> Layer:
    W = rng.standard_normal((in_size, out_size)) * 0.1
    theta = np.zeros(out_size)
    return Layer(W=W, theta=theta, activation=logistic)


def test_example_mlp_forward_pass() -> None:
    rng = np.random.default_rng(7)
    mlp = MLP(layers=[
        _make_sigmoid_layer(4, 8, rng),    # hidden layer 1
        _make_sigmoid_layer(8, 4, rng),    # hidden layer 2
        _make_sigmoid_layer(4, 1, rng),    # output layer
    ])
    x = np.array([0.5, -0.3, 1.0, 0.2])
    out = mlp.forward(x)
    assert out.shape == (1,)
    assert 0.0 < float(out[0]) < 1.0   # logistic output in (0, 1)


# ---------------------------------------------------------------------------
# Backpropagation — §4.3 (eq. 26–28)
# ---------------------------------------------------------------------------

def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error cost function E (eq. 26)."""
    return float(np.mean((y_true - y_pred) ** 2)) / 2.0


def backprop_gradient_stub(
    mlp: MLP,
    x: np.ndarray,
    y_true: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stub illustrating BP gradient structure (§4.3).

    Full implementation requires storing intermediate net inputs and activations,
    then propagating the delta rule backwards layer by layer. This stub returns
    zero-valued gradient tensors of the correct shape to show the structure.
    """
    gradients: list[tuple[np.ndarray, np.ndarray]] = []
    for layer in mlp.layers:
        dW = np.zeros_like(layer.W)       # ∂E / ∂W^(m)
        dtheta = np.zeros_like(layer.theta)  # ∂E / ∂θ^(m)
        gradients.append((dW, dtheta))
    return gradients


# ---------------------------------------------------------------------------
# Linear separability and the XOR problem — §2.2, §3.2
# ---------------------------------------------------------------------------

def is_linearly_separable_xor() -> bool:
    """XOR is not linearly separable: perceptron learning cannot converge (§3.2)."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([-1, 1, 1, -1], dtype=float)    # XOR labels
    p = Perceptron(n_inputs=2)
    cycles = perceptron_learn(p, X, y, max_cycles=500)
    return cycles < 500   # returns False — did not converge


def test_example_xor_requires_mlp() -> None:
    assert not is_linearly_separable_xor()   # SLP cannot learn XOR


# ---------------------------------------------------------------------------
# VC dimension — §3.5
# ---------------------------------------------------------------------------

def vc_dimension_perceptron(n_inputs: int) -> int:
    """VC-dimension of an n-input linear threshold gate (LTG) is n+1 (§3.5)."""
    return n_inputs + 1


def test_example_vc_dimension() -> None:
    assert vc_dimension_perceptron(2) == 3    # 2D: can shatter 3 points in general position
    assert vc_dimension_perceptron(784) == 785  # e.g., MNIST pixel input


# uncovered: pocket algorithm — variant for non-separable patterns; secondary to core BP
# uncovered: second-order learning methods (§8) — Newton, Quasi-Newton, Levenberg-Marquardt;
#            require Hessian machinery not central to the survey's main contribution
# uncovered: fault-tolerant learning (§10) — weight perturbation and node fault models;
#            specialist topic beyond the core perceptron/MLP narrative
# uncovered: deep learning connections (§11) — survey maps MLP→CNN/RNN/Transformer;
#            the deep-learning architecture details are their own separate papers
# uncovered: generalization and regularization (§5) — weight decay, early stopping,
#            dropout sketched at the survey level; would need dedicated paper treatment
