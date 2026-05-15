"""
Detorakis, Bartley & Neftci (2018) — "Contrastive Hebbian Learning with Random
Feedback Weights"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
import random
from dataclasses import dataclass, field
from typing import Callable


# ── Network Architecture ──────────────────────────────────────────────────────

@dataclass
class Layer:
    """One layer in a feed-forward network with continuous-time dynamics."""
    size: int
    state: list[float] = field(default_factory=list)   # paper: x_k^i — neuron state
    bias: list[float]  = field(default_factory=list)   # paper: b_k^i

    def __post_init__(self) -> None:
        if not self.state:
            self.state = [0.0] * self.size
        if not self.bias:
            self.bias = [0.0] * self.size


@dataclass
class CHL_Network:
    """
    Feed-forward network with matching feedback connections.

    paper §Materials & Methods: L layers total; layer 0 = input, layer L = output.
    W_k: feed-forward weight matrix from layer k-1 to k (shape m × n).
    V_k: feedback weight matrix from layer k to k-1 (shape n × m).
      - In CHL:  V_k = W_k^T  (weight symmetry)
      - In rCHL: V_k = G_k    (fixed random matrix)
    """
    layers: list[Layer]
    W: list[list[list[float]]]    # paper: W_k  — forward weights
    V: list[list[list[float]]]    # paper: V_k  — feedback weights (T or random)
    gamma: float = 0.5            # paper: γ — feedback gain
    learning_rate: float = 0.01   # paper: η


# ── Nonlinearity ──────────────────────────────────────────────────────────────

def lipschitz_activation(x: float) -> float:
    """
    f_k: Lipschitz continuous nonlinearity (paper §Materials & Methods).

    Any Lipschitz-continuous function qualifies. Sigmoid is the canonical choice;
    the Lipschitz constant α_k = max|f'| bounds gradient norms.
    """
    return 1.0 / (1.0 + math.exp(-x))


# ── Continuous-Time Neural Dynamics ──────────────────────────────────────────

def layer_dynamics(
    x_k: list[float],           # current state of layer k
    x_prev: list[float],        # state of layer k-1 (feed-forward input)
    x_next: list[float],        # state of layer k+1 (feedback input); zeros in free phase at top
    W_k: list[list[float]],     # feed-forward weights
    V_k_next: list[list[float]],# feedback weights from layer k+1
    b_k: list[float],           # biases
    gamma: float,
    f: Callable[[float], float] = lipschitz_activation,
) -> list[float]:
    """
    dx_k/dt = -x_k + f(W_k · x_{k-1} + γ V_{k+1} · x_{k+1} + b_k)

    paper eq. (1) for CHL and eq. (2) for rCHL (same structure, different V).

    The feedback term γ V · x_{k+1} couples the layer to higher layers, allowing
    activity to propagate backwards during the clamped phase.
    """
    n = len(x_k)
    deriv = []
    for j in range(n):
        ff = sum(W_k[j][i] * x_prev[i] for i in range(len(x_prev)))
        fb = gamma * sum(V_k_next[j][i] * x_next[i] for i in range(len(x_next)))
        deriv.append(-x_k[j] + f(ff + fb + b_k[j]))
    return deriv


def euler_step(state: list[float], deriv: list[float], dt: float) -> list[float]:
    """Forward Euler integration step (paper Algorithm 1, inner loop)."""
    return [s + dt * d for s, d in zip(state, deriv)]


# ── Two-Phase Learning Protocol ───────────────────────────────────────────────

class PhaseActivations:
    """
    Equilibrium activations collected at the end of each phase.

    paper §Materials & Methods "Contrastive Hebbian Learning":
    x̂_k = clamped phase equilibrium (target clamped at output)
    x̌_k = free phase equilibrium    (output unclamped; network runs freely)
    """
    def __init__(self, n_layers: int) -> None:
        self.clamped: list[list[float]] = [[] for _ in range(n_layers)]   # paper: x̂_k
        self.free:    list[list[float]] = [[] for _ in range(n_layers)]   # paper: x̌_k


def run_phase(
    net: CHL_Network,
    phase: str,                  # "clamped" or "free"
    x_input: list[float],
    x_target: list[float] | None,
    t_f: float = 10.0,
    dt: float = 0.01,
) -> list[list[float]]:
    """
    Simulate one phase to equilibrium using Forward Euler (paper Algorithm 1).

    Free phase:   input clamped at layer 0; output layer evolves freely.
    Clamped phase: input clamped at layer 0; target clamped at layer L;
                   hidden layers evolve under eq. (1)/(2).
    """
    net.layers[0].state = list(x_input)
    if phase == "clamped" and x_target is not None:
        net.layers[-1].state = list(x_target)

    steps = int(t_f / dt)
    for _ in range(steps):
        for k in range(1, len(net.layers) - (0 if phase == "free" else 1)):
            x_next = net.layers[k + 1].state if k + 1 < len(net.layers) else [0.0] * net.layers[k].size
            d = layer_dynamics(
                net.layers[k].state,
                net.layers[k - 1].state,
                x_next,
                net.W[k - 1],
                net.V[k - 1] if k < len(net.V) else [[0.0]],
                net.layers[k].bias,
                net.gamma,
            )
            net.layers[k].state = euler_step(net.layers[k].state, d, dt)

    return [list(layer.state) for layer in net.layers]


# ── Hebbian Weight Update ────────────────────────────────────────────────────

def contrastive_weight_update(
    x_clamped: list[list[float]],   # x̂_k for each layer
    x_free: list[list[float]],      # x̌_k for each layer
    eta: float,
    gamma: float,
    n_layers: int,
) -> list[list[list[float]]]:
    """
    ΔW_k = η γ^{k-L} (x̂_k ⊗ x̂_{k-1} - x̌_k ⊗ x̌_{k-1})

    paper eq. (total_w a): outer-product Hebbian update; the difference between
    clamped and free co-activations. The γ^{k-L} factor decays the update for
    layers further from the output (earlier layers get smaller updates).
    """
    L = n_layers - 1
    dW = []
    for k in range(1, n_layers):
        gamma_factor = gamma ** (k - L)
        c_k   = x_clamped[k]
        c_km1 = x_clamped[k - 1]
        f_k   = x_free[k]
        f_km1 = x_free[k - 1]
        dW_k = [
            [eta * gamma_factor * (c_k[j] * c_km1[i] - f_k[j] * f_km1[i])
             for i in range(len(c_km1))]
            for j in range(len(c_k))
        ]
        dW.append(dW_k)
    return dW


def contrastive_bias_update(
    x_clamped: list[list[float]],
    x_free: list[list[float]],
    eta: float,
    gamma: float,
    n_layers: int,
) -> list[list[float]]:
    """
    Δb_k = η γ^{k-L} (x̂_k - x̌_k)   — paper eq. (total_w b)
    """
    L = n_layers - 1
    db = []
    for k in range(1, n_layers):
        gf = gamma ** (k - L)
        db.append([eta * gf * (c - f) for c, f in zip(x_clamped[k], x_free[k])])
    return db


# ── Random Feedback Matrices (rCHL) ──────────────────────────────────────────

def random_feedback_matrix(n_out: int, n_in: int, scale: float = 0.1) -> list[list[float]]:
    """
    G_k — fixed random matrix replacing W_k^T in rCHL (paper §Random CHL).

    Drawn once at initialisation and kept fixed throughout learning. By analogy
    with Feedback Alignment (Lillicrap et al. 2016), the forward weights align
    with the random feedback matrices during training.
    """
    return [[random.gauss(0.0, scale) for _ in range(n_in)] for _ in range(n_out)]


def build_rchl_network(
    layer_sizes: list[int],
    gamma: float = 0.5,
    feedback_scale: float = 0.1,
) -> CHL_Network:
    """Construct rCHL network: forward weights random, feedback weights random and fixed."""
    layers = [Layer(size=s) for s in layer_sizes]
    L = len(layer_sizes)
    W = [random_feedback_matrix(layer_sizes[k], layer_sizes[k - 1])
         for k in range(1, L)]
    G = [random_feedback_matrix(layer_sizes[k - 1], layer_sizes[k], feedback_scale)
         for k in range(1, L)]
    return CHL_Network(layers=layers, W=W, V=G, gamma=gamma)


# ── Biological Plausibility Notes ────────────────────────────────────────────

class BiologicalPlausibilityProperty:
    """
    Checklist of biological plausibility properties (paper §Introduction).

    CHL satisfies: continuous nonlinear dynamics, no explicit derivatives,
    synchronous coupled information flow, grounded in Hebb's rule.
    rCHL additionally removes weight symmetry, the primary remaining implausibility.
    """
    no_weight_symmetry: bool         # rCHL: True (random G replaces W^T)
    continuous_dynamics: bool        # both CHL and rCHL: True (ODE-based)
    no_explicit_derivatives: bool    # both: True (no chain rule computed)
    local_plasticity_rule: bool      # both: True (outer product of adjacent layers)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_euler_step() -> None:
    # Euler step integrates correctly for constant derivative
    state = [1.0, 2.0]
    deriv = [0.5, -0.5]
    new_state = euler_step(state, deriv, dt=0.1)
    assert abs(new_state[0] - 1.05) < 1e-9
    assert abs(new_state[1] - 1.95) < 1e-9


def test_example_contrastive_update_direction() -> None:
    # when clamped correlations > free correlations, weights should increase
    x_c = [[1.0], [0.8], [0.9]]   # clamped activations per layer
    x_f = [[1.0], [0.4], [0.4]]   # free activations per layer
    dW = contrastive_weight_update(x_c, x_f, eta=0.1, gamma=1.0, n_layers=3)
    # layer 1 update: 0.1*(0.8*1.0 - 0.4*1.0) = 0.04
    assert dW[0][0][0] > 0.0


def test_example_random_feedback_shape() -> None:
    # random feedback matrix has correct shape
    G = random_feedback_matrix(n_out=4, n_in=8)
    assert len(G) == 4
    assert len(G[0]) == 8


def test_example_rchl_network_builds() -> None:
    # network construction completes with correct layer count
    net = build_rchl_network([4, 6, 3])
    assert len(net.layers) == 3
    assert len(net.W) == 2
    assert len(net.V) == 2


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: pseudospectra analysis of weight matrices — linear algebra tool for
#            analysing stability of non-normal matrices; requires specialised
#            numerical routines and is not the core algorithmic contribution
# uncovered: XOR and MNIST classification experiments — empirical validation;
#            training loop follows the rCHL algorithm already modelled above
# uncovered: parameter sensitivity analysis (γ, η, distribution of G) — extensive
#            ablation study; the code already exposes all relevant parameters
# uncovered: convergence proof sketch (Xie & Seung equivalence to BP at small γ) —
#            mathematical argument, not illuminated by code
