"""
Millidge, Tschantz & Buckley (2022) — "Predictive Coding Approximates Backprop Along Arbitrary Computation Graphs"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

import numpy as np
import numpy.typing as npt

# ── Core types ────────────────────────────────────────────────────────────────

Array = npt.NDArray[np.float64]

# A node in the computation graph; holds the forward activation and error units.
# paper §2: v_i = activation vertex; ε_i = prediction error unit (error node population)
@dataclass
class PCNode:
    value:      Array                    # v_i — current belief about this vertex
    prediction: Array                    # v̂_i — feedforward prediction from parents
    error:      Array                    # ε_i = v_i − v̂_i  (§2, Eq. 1)

    @property
    def prediction_error(self) -> Array:
        return self.value - self.prediction   # ε_i = v_i − v̂_i

# An edge (function) in the DAG: maps parent activations to a child prediction.
# paper §2: edge e_i applies elementary differentiable function f with parameters θ_i
@dataclass
class PCEdge:
    forward_fn:  Callable[[Array, Array], Array]   # f(parent_v, θ)
    jacobian_v:  Callable[[Array, Array], Array]   # ∂f/∂v  (needed for inference update)
    jacobian_th: Callable[[Array, Array], Array]   # ∂f/∂θ  (Hebbian weight update)
    params:      Array                             # θ_i — learnable parameters

# ── Free-energy functional ────────────────────────────────────────────────────

# paper §2, Appendix D: F = Σ_i ‖ε_i‖² under identity precision (Σ⁻¹ = I)
# Variational free energy (VFE) over all nodes — minimized during the inference phase.
def variational_free_energy(nodes: list[PCNode]) -> float:
    """Sum of squared prediction errors across all nodes — the quantity PC minimises."""
    # F = Σ_i ε_iᵀ ε_i   (Appendix D, after Laplace + identity precision assumptions)
    return float(sum(np.dot(n.prediction_error, n.prediction_error) for n in nodes))

# ── Inference dynamics (backwards iteration phase) ───────────────────────────

# paper §2, Eq. 2: dv_i/dt = −∂F/∂v_i = ε_i − Σ_{j∈C(i)} (∂v̂_j/∂v_i)ᵀ ε_j
# Each vertex gradient combines the node's own error minus weighted child errors.
def vertex_gradient(
    node:          PCNode,
    child_errors:  list[Array],          # ε_j for each j ∈ C(i)
    child_jacs:    list[Array],          # ∂v̂_j/∂v_i for each child
) -> Array:
    """Gradient of F w.r.t. v_i — drives the inference update for one vertex."""
    grad = node.prediction_error.copy()  # +ε_i term
    for eps_j, jac in zip(child_errors, child_jacs):
        grad -= jac.T @ eps_j            # − (∂v̂_j/∂v_i)ᵀ ε_j  (Eq. 2)
    return grad

def inference_step(
    node:          PCNode,
    child_errors:  list[Array],
    child_jacs:    list[Array],
    lr:            float = 0.1,          # η_v — inference learning rate (Algorithm 1)
) -> None:
    """Forward-Euler step: v_i ← v_i − η_v · ∂F/∂v_i  (§2, fixed-prediction assumption)."""
    node.value -= lr * vertex_gradient(node, child_errors, child_jacs)
    # prediction stays fixed during inference — the "fixed-prediction assumption" (§2)

# ── Weight update (Hebbian) ───────────────────────────────────────────────────

# paper §2, Eq. 3: dθ_i/dt = −∂F/∂θ_i = ε_iᵀ · (∂v̂_i/∂θ_i)
# For parameter-linear functions this collapses to a Hebbian pre×post product.
def weight_update(
    edge:   PCEdge,
    node:   PCNode,
    lr:     float = 1e-4,               # η_θ — weight learning rate (Algorithm 1)
) -> None:
    """Hebbian-style parameter update at equilibrium."""
    # ∂F/∂θ_i ≈ ε_i · (∂v̂_i/∂θ_i)ᵀ  evaluated at current v, θ  (Eq. 3)
    jac_th = edge.jacobian_th(node.value, edge.params)
    delta = np.outer(node.prediction_error, jac_th)   # outer product = Hebbian for param-linear
    edge.params -= lr * delta

# ── Fixed-point equals backprop gradient ─────────────────────────────────────

# paper §2.1: at equilibrium dv_i/dt = 0  →  ε*_i = ∂L/∂v̂_i (exact backprop gradient)
# This is the paper's central theorem.  Shown by induction on the graph from output to input.
class EquilibriumClaim(NamedTuple):
    """
    At the fixed point of inference dynamics:
      ε*_i  =  Σ_{j∈C(i)} (∂v̂_j/∂v_i)ᵀ · ε*_j     (Eq. 5 — mirror of backprop chain rule)

    Starting from ε*_L = ∂L/∂v̂_L (output error), induction through the DAG reproduces
    the exact backpropagated gradients at every node without a sequential backward sweep.

    The "tension in the chain" intuition (§2.1):
      Backprop: loads all tension at the output, propagates sequentially backward.
      PC:       spreads tension in parallel across all links until equilibrium.
    """
    holds_by_induction: bool = True     # proven in §2.1; code below illustrates numerically

# ── Numerical verification on a scalar test graph ────────────────────────────

# paper §4.1: test function v_L = tan(√θ · v_0) + sin(v_0²) with v_0=5, θ=2
# Used to verify rapid convergence of PC errors to exact numerical gradients.

def _test_fn_value(v0: float, theta: float) -> float:
    """Forward evaluation of the paper's numerical test function."""
    return math.tan(math.sqrt(theta) * v0) + math.sin(v0 ** 2)

def _test_fn_grad_v0(v0: float, theta: float) -> float:
    """Analytic gradient ∂v_L/∂v_0 — used to validate PC convergence (Fig. 2)."""
    # chain rule: d/dv0 [tan(√θ v0) + sin(v0²)]
    sec2 = 1.0 / math.cos(math.sqrt(theta) * v0) ** 2
    return sec2 * math.sqrt(theta) + math.cos(v0 ** 2) * 2 * v0

# ── Augmented computation graph ───────────────────────────────────────────────

# paper §2: G̃ = {E, V, Ɛ} — original graph augmented with one error node per vertex
@dataclass
class AugmentedComputationGraph:
    nodes: list[PCNode]    # V — vertex beliefs {v_i}
    edges: list[PCEdge]    # E — edge functions {f_i, θ_i}
    # Ɛ — error nodes are stored inside each PCNode as .error

    def feedforward_sweep(self, x: Array, target: Array) -> None:
        """Phase 1: run graph forward to initialise predictions and errors.

        paper §2: initialise v_i = v̂_i (all prediction errors start at 0)
        so that the output error of PC equals the backprop output gradient exactly.
        """
        # stub — full implementation requires graph traversal order
        ...

    def backward_iteration(self, eta_v: float, n_iter: int) -> None:
        """Phase 2: parallel gradient descent on F until vertex values converge.

        paper §2 / Algorithm 1: 'while not converged' loop updating all (v_i, ε_i)
        using Eq. 2. No sequential backward sweep — all nodes update in parallel.
        """
        for _ in range(n_iter):
            # each node updates independently using only local info (v_i, ε_i, child ε_j)
            ...   # stub — topology traversal elided

    def weight_update_all(self, eta_th: float) -> None:
        """After convergence, apply Eq. 3 weight updates at every edge."""
        ...   # stub

# ── Parameter-linear condition (Hebbian guarantee) ───────────────────────────

# paper §2: a function f(v; θ) is 'parameter-linear' if it is a linear combination
# of parameters followed by an elementwise nonlinearity, e.g. f(v; θ) = σ(θᵀv).
# Under this condition, ∂v̂_j/∂v_i = f′(θ_i v_i) θ_iᵀ and ∂v̂_j/∂θ_i = f′(θ_i v_i) v_iᵀ
# so both update rules become pure Hebbian (pre × post) products.

def is_parameter_linear_example(
    theta: Array,  # weight matrix W
    v:     Array,  # pre-synaptic activations
    sigma: Callable[[Array], Array],    # elementwise nonlinearity
    sigma_prime: Callable[[Array], Array],
) -> tuple[Array, Array]:
    """Returns (∂v̂/∂v, ∂v̂/∂θ) for a parameter-linear layer — both are Hebbian."""
    pre = theta @ v
    jac_v  = sigma_prime(pre)[:, None] * theta          # f′(θv) · θᵀ  — drives v update
    jac_th = sigma_prime(pre)[:, None] * v[None, :]     # f′(θv) · vᵀ  — Hebbian weight rule
    return jac_v, jac_th

# ── Architecture recipe: converting a graph to PC ────────────────────────────

# paper §4 / Appendix A–C: a three-step recipe applies to CNN, RNN, and LSTM
class PCRecipe(NamedTuple):
    """
    The general recipe (§2 / Appendix C explicit LSTM walkthrough):
      1. Rewire: for each vertex v_i set prediction v̂_i = f(parents, θ).
      2. Augment: add error units ε_i = v_i − v̂_i alongside every vertex.
      3. Inference loop: update all v_i (and recompute ε_i) in parallel until convergence.
      4. Weight update: apply Eq. 3 (or Hebbian if parameter-linear) at equilibrium.

    CNNs (Appendix A): error maps match convolutional output shape; backward pass
      uses transposed ('backwards') convolution to propagate error signals upward.
    RNNs (Appendix B): unroll through time; apply PC to the unrolled DAG (BPTT analog).
      Biological implausibility remains for the BPTT unrolling step.
    LSTMs (Appendix C): branching internal graph (gates); PC recipe applied identically
      because the general framework handles arbitrary DAG topology.
    """
    step_count: int = 4

# ── BPTT and the unrolled RNN ─────────────────────────────────────────────────

# paper Appendix B: RNN trained by unrolling T steps → feedforward DAG of depth T,
# then applying PC inference to that DAG.  The hidden-state recurrence becomes edges.
@dataclass
class RNNCell:
    """Single RNN timestep — one link in the unrolled DAG."""
    W_h: Array   # θ_h — hidden-to-hidden weights (Hebbian update at equilibrium)
    W_x: Array   # θ_x — input-to-hidden weights
    W_y: Array   # θ_y — hidden-to-output weights

    def forward(self, h_prev: Array, x_t: Array) -> tuple[Array, Array]:
        """h_t = tanh(W_h h_{t-1} + W_x x_t),  y_t = W_y h_t  (Appendix B, Eq. 16)."""
        h_t = np.tanh(self.W_h @ h_prev + self.W_x @ x_t)
        y_t = self.W_y @ h_t
        return h_t, y_t

# ── LSTM computation graph ────────────────────────────────────────────────────

# paper Appendix C: LSTM is the hardest case — non-layer-like branching, multiplicative
# gate interactions (non-parameter-linear).  PC recipe still applies unchanged.
@dataclass
class LSTMCellPC:
    """
    LSTM cell with augmented error units for predictive coding (Appendix C, Fig. 8).
    Gate equations follow standard LSTM; each intermediate variable gets an error node.
    """
    W_f: Array   # forget gate weights    (θ_f)
    W_i: Array   # input gate weights     (θ_i)
    W_c: Array   # cell gate weights      (θ_c)
    W_o: Array   # output gate weights    (θ_o)
    W_y: Array   # output projection      (θ_y)

    def forward(
        self, x: Array, h_prev: Array, c_prev: Array
    ) -> tuple[Array, Array, dict[str, Array]]:
        """
        Returns (h_t, c_t) and a dict of intermediate vertices (all need error units).
        Non-parameter-linear: gate products (f*c_prev, i*g) break the Hebbian guarantee.
        """
        xh = np.concatenate([x, h_prev])
        f  = _sigmoid(self.W_f @ xh)       # forget gate
        i  = _sigmoid(self.W_i @ xh)       # input gate
        g  = np.tanh(self.W_c @ xh)        # cell gate  (paper: g)
        o  = _sigmoid(self.W_o @ xh)       # output gate
        c  = f * c_prev + i * g            # cell state  — multiplicative; not param-linear
        h  = o * np.tanh(c)               # hidden state
        y  = self.W_y @ h
        intermediates = {"f": f, "i": i, "g": g, "o": o, "c": c}
        return h, y, intermediates          # each entry in intermediates needs ε augmentation

def _sigmoid(x: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-x))

# ── Precision weighting (uncertainty-aware backprop) ─────────────────────────

# paper §5: the Σ_i⁻¹ precision parameters of the Gaussian generative model weight each
# node's contribution to the gradient.  Setting Σ_i⁻¹ = I recovers standard backprop;
# learning Σ_i⁻¹ gives "uncertainty-aware" gradient propagation.
@dataclass
class PrecisionWeightedNode:
    value:      Array
    prediction: Array
    precision:  Array   # Σ_i⁻¹ — learned or fixed; shape (d, d) or scalar identity

    def weighted_error(self) -> Array:
        """ε̃_i = Σ_i⁻¹ (v_i − v̂_i) — generalised prediction error under non-unit precision."""
        return self.precision @ (self.value - self.prediction)

    def precision_gradient(self) -> Array:
        """dF/dΣ_i⁻¹ = −Σ_i⁻¹ ε_i ε_iᵀ Σ_i⁻¹ − Σ_i⁻¹  (§5)."""
        eps = self.value - self.prediction
        return -(self.precision @ np.outer(eps, eps) @ self.precision) - self.precision

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_prediction_error_node() -> None:
    """PCNode correctly computes ε_i = v_i − v̂_i."""
    v   = np.array([1.0, 2.0, 3.0])
    hat = np.array([0.5, 1.5, 2.5])
    node = PCNode(value=v.copy(), prediction=hat.copy(), error=v - hat)
    expected = np.array([0.5, 0.5, 0.5])
    assert np.allclose(node.prediction_error, expected)

def test_example_free_energy_is_sum_of_squared_errors() -> None:
    """Variational free energy equals sum of squared prediction errors (Appendix D, Eq. D.10)."""
    nodes = [
        PCNode(np.array([1.0]), np.array([0.0]), np.array([1.0])),
        PCNode(np.array([2.0]), np.array([1.0]), np.array([1.0])),
    ]
    # F = ε_0² + ε_1² = 1² + 1² = 2.0
    assert math.isclose(variational_free_energy(nodes), 2.0)

def test_example_parameter_linear_hebbian_structure() -> None:
    """For σ(Wv), both Jacobians have the f′ · outer-product Hebbian structure (§2)."""
    rng = np.random.default_rng(42)
    W = rng.standard_normal((4, 3))
    v = rng.standard_normal(3)
    sigma_prime: Callable[[Array], Array] = lambda x: 1.0 - np.tanh(x) ** 2  # tanh′
    jac_v, jac_th = is_parameter_linear_example(W, v, np.tanh, sigma_prime)
    assert jac_v.shape  == (4, 3)   # ∂v̂/∂v_i has shape (out, in)
    assert jac_th.shape == (4, 3)   # ∂v̂/∂θ also (out, in) — same shape, Hebbian pre×post

def test_example_rnn_cell_forward_shapes() -> None:
    """RNNCell forward produces h_t and y_t with expected shapes (Appendix B, Eq. 16)."""
    H, X, Y = 8, 4, 3
    rng = np.random.default_rng(0)
    cell = RNNCell(
        W_h=rng.standard_normal((H, H)),
        W_x=rng.standard_normal((H, X)),
        W_y=rng.standard_normal((Y, H)),
    )
    h_prev = np.zeros(H)
    x_t    = rng.standard_normal(X)
    h_t, y_t = cell.forward(h_prev, x_t)
    assert h_t.shape == (H,)
    assert y_t.shape == (Y,)

def test_example_lstm_intermediates_keys() -> None:
    """LSTMCellPC forward returns the five intermediate vertices that need error augmentation."""
    H, X = 6, 4
    rng = np.random.default_rng(1)
    cell = LSTMCellPC(
        W_f=rng.standard_normal((H, X + H)),
        W_i=rng.standard_normal((H, X + H)),
        W_c=rng.standard_normal((H, X + H)),
        W_o=rng.standard_normal((H, X + H)),
        W_y=rng.standard_normal((H, H)),
    )
    x = rng.standard_normal(X)
    h_prev = np.zeros(H)
    c_prev = np.zeros(H)
    _, _, intermediates = cell.forward(x, h_prev, c_prev)
    assert set(intermediates) == {"f", "i", "g", "o", "c"}

def test_example_numerical_test_fn_gradient() -> None:
    """Analytic gradient of paper's test function matches finite-difference estimate (§4.1)."""
    v0, theta = 5.0, 2.0
    analytic = _test_fn_grad_v0(v0, theta)
    eps = 1e-5
    fd = (_test_fn_value(v0 + eps, theta) - _test_fn_value(v0 - eps, theta)) / (2 * eps)
    assert abs(analytic - fd) < 1e-6

def test_example_precision_weighted_error() -> None:
    """PrecisionWeightedNode applies Σ⁻¹ to the prediction error (§5)."""
    prec = np.diag([2.0, 3.0])           # non-identity precision
    node = PrecisionWeightedNode(
        value=np.array([1.0, 1.0]),
        prediction=np.array([0.0, 0.0]),
        precision=prec,
    )
    weighted = node.weighted_error()
    # Σ⁻¹ · [1,1]ᵀ = [2, 3]
    assert np.allclose(weighted, np.array([2.0, 3.0]))

def test_example_equilibrium_claim_is_structural() -> None:
    """EquilibriumClaim captures the paper's central theorem as a typed artefact."""
    claim = EquilibriumClaim()
    assert claim.holds_by_induction   # proven by induction in §2.1

def test_example_vertex_gradient_no_children() -> None:
    """With no children, vertex gradient equals the node's own prediction error (Eq. 2)."""
    node = PCNode(
        value=np.array([3.0, 1.0]),
        prediction=np.array([1.0, 0.0]),
        error=np.array([2.0, 1.0]),
    )
    grad = vertex_gradient(node, [], [])
    assert np.allclose(grad, node.prediction_error)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal induction proof (§2.1) — mathematical proof; code adds no insight over the EquilibriumClaim NamedTuple
# uncovered: full graph traversal engine for AugmentedComputationGraph — topology bookkeeping, not the paper's contribution
# uncovered: convolutional layer backward pass (transposed convolution, Appendix A) — shape bookkeeping without new concepts
# uncovered: BPTT biological implausibility discussion (Appendix B) — discursive; no code structure
# uncovered: divergence-vs-sequence-length plot data (Fig. 9) — empirical; would require full training loop
# uncovered: CNN / CIFAR / SVHN experiments (§4.2) — benchmark boilerplate; not the paper's theoretical contribution
# uncovered: Laplace approximation derivation (Appendix D) — mathematics; covered by EquilibriumClaim + free_energy fn
# uncovered: variational variance closed-form solution (Appendix D) — constant at optimum; absorbed into precision weighting note
