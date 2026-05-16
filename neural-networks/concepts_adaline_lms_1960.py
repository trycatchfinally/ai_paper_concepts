"""
Widrow & Hoff (1960) — "Adaptive Switching Circuits"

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

# ── Neuron element (§B — A Neuron Element) ───────────────────────────────────

@dataclass
class AdaptiveNeuron:
    """
    Single adaptive neuron (Fig. 1). Inputs are ±1 (not 0/1).
    Weights include a bias weight a_0 whose input is permanently tied to +1.
    Output = +1 if Σ a_i · s_i > 0, else -1.
    Only linearly-separable truth functions are realizable.
    """
    weights: list[float]   # a_0, a_1, ..., a_n  (a_0 = bias / level control)

    def net_input(self, pattern: list[float]) -> float:
        # pattern = [+1, s_1, s_2, ..., s_n] with explicit +1 prepended for a_0
        return sum(w * s for w, s in zip(self.weights, pattern))

    def output(self, pattern: list[float]) -> int:
        return +1 if self.net_input(pattern) >= 0 else -1

# ── ADALINE machine (§C — An Adaptive Pattern Classifier) ────────────────────

@dataclass
class Adaline:
    """
    ADaptive LInear NEuron: physical machine built at Stanford (~lunch-pail size).
    4×4 toggle-switch input array → 16 input lines + 1 bias = 17 weights total.
    Training: operator presents pattern + desired output; machine adjusts weights.
    """
    num_inputs: int                        # n input lines (16 for the 4×4 Adaline)
    weights:    list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.weights:
            self.weights = [0.0] * (self.num_inputs + 1)  # +1 for bias a_0

    @property
    def num_weights(self) -> int:
        return len(self.weights)   # paper: 17 weights for the 4×4 Adaline

# ── LMS weight update rule (§C, §D) ──────────────────────────────────────────

class TrainingPattern(NamedTuple):
    """One example presented to the adaptive neuron during training."""
    inputs:  list[float]   # s = [+1, s_1, ..., s_n]; ±1 values
    desired: float         # d(k): desired output for this pattern (+1 or -1)

def lms_update(
    weights:  list[float],
    pattern:  TrainingPattern,
    step_size: float | None = None,
) -> tuple[list[float], float]:
    """
    LMS (Least-Mean-Squares) / Widrow-Hoff delta rule.

    The error ε = d(k) - Σ a_j · s_j(k)  (error before quantization, §D).
    Update: Δa_j = k · s_j(k) · ε(k)   (eq. 13: ∂ε²/∂a_j = -2·s_j·ε)

    Paper's manual procedure: set k = 1/(2(n+1)) so that Σ(Δa_j · s_j) = ε,
    driving ε exactly to zero for the current pattern (one-shot per pattern).

    Returns updated weights and measured error before update.
    """
    n = len(weights) - 1   # number of inputs (excluding bias)
    if step_size is None:
        step_size = 1.0 / (2.0 * (n + 1))  # paper's canonical k for Adaline

    inputs = pattern.inputs
    net = sum(w * s for w, s in zip(weights, inputs))
    error = pattern.desired - net   # ε(k)

    new_weights = [w + step_size * s * error
                   for w, s in zip(weights, inputs)]
    return new_weights, error

# ── Error surface and convergence theory (§D — Statistical Theory) ────────────

@dataclass
class MSESurface:
    """
    Mean-square error ε² as a function of weight settings is exactly parabolic
    (quadratic bowl) in n+1 dimensions. Gradient descent on this surface finds
    the global minimum — no local minima (§D).
    Analogue of Wiener's optimum continuous filter in the discrete domain.
    """
    num_weights: int   # dimensions of the error surface

    @property
    def is_unimodal(self) -> bool:
        # quadratic surface → single global minimum; gradient descent always converges
        return True

def learning_time_constant(n: int, step_size: float) -> float:
    """
    τ = 1/(2k)  where k is the gradient step size (§D, flow-graph analysis).
    For k = 1/(2(n+1)): τ = n+1 patterns.
    Paper reports: 4×4 Adaline (n=16) → τ ≈ 17 patterns (Fig. 5 confirms this).
    """
    return 1.0 / (2.0 * step_size)

# ── Misadjustment formulas (§D) ───────────────────────────────────────────────

def misadjustment_fresh_patterns(n: int, tau: float) -> float:
    """
    M = (n+1) / (2τ)   (eq. 14)
    Misadjustment when a fresh pattern is used each iteration cycle.
    M = fractional increase in MSE above the optimal minimum.
    """
    return (n + 1) / (2.0 * tau)

def misadjustment_fixed_set(n: int, num_patterns: int) -> float:
    """
    M = (n+1) / N   (eq. 16)
    Misadjustment when adapting on a fixed set of N patterns repeated over
    several time constants (τ >> N scenario).
    Rule of thumb: N ≥ 5·(n+1) gives M ≤ 20%.
    """
    return (n + 1) / float(num_patterns)

def misadjustment_one_shot(n: int) -> float:
    """
    M = 1/2   (eq. 15)
    Special case: one-shot adaption (bringing ε to zero each step),
    τ = n+1, so M = (n+1)/(2(n+1)) = 1/2 regardless of n.
    """
    return 0.5

# ── Multi-neuron network (§F — Networks of Adaptive Neurons) ─────────────────

@dataclass
class MadalineNetwork:
    """
    Multiple Adalines (MADALINE) for non-linearly separable patterns.
    Two Adalines combined with responsibility assignment:
    - For desired +1: the neuron with smallest |ε| adapts; the other is frozen.
    - For desired -1: both adapt normally.
    - Output is +1 if either machine outputs +1 (OR combination).
    No teacher assigns responsibility — the combination does it automatically.
    Neurons here are modeled as AdaptiveNeuron (which has the output/net_input logic).
    """
    neurons: list[AdaptiveNeuron]

    def classify(self, pattern: list[float]) -> int:
        outputs = [n.output(pattern) for n in self.neurons]
        # OR rule: +1 if any neuron fires +1
        return +1 if any(v == 1 for v in outputs) else -1

    def responsible_neuron_index(self, pattern: list[float]) -> int:
        """For desired +1: assign responsibility to the neuron closest to firing."""
        errors = [abs(n.net_input(pattern)) for n in self.neurons]
        return errors.index(min(errors))   # smallest |net| → nearest decision boundary

# ── Adaptive voting / reliability applications (§H) ──────────────────────────

@dataclass
class AdaptiveVoter:
    """
    Von Neumann majority-vote scheme made adaptive (§H).
    Weights a_i on each machine's vote are adjusted to give higher weight
    to more reliable machines. Equivalent structure to the adaptive neuron.
    Self-healing: a single correct machine can dominate with enough training.
    """
    num_machines: int
    vote_weights: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.vote_weights:
            self.vote_weights = [1.0] * self.num_machines  # initially equal votes

    def vote(self, machine_outputs: list[int]) -> int:
        weighted_sum = sum(w * v for w, v in zip(self.vote_weights, machine_outputs))
        return +1 if weighted_sum >= 0 else -1

# ── Content-addressable memory vision (§H) ────────────────────────────────────

@dataclass
class AssociativeMemoryRegister:
    """
    Vision from §H: each memory register contains an Adaline (or network).
    Central control broadcasts a request pattern to all registers simultaneously.
    Registers whose classifier outputs +1 reply — parallel content-addressed retrieval.
    Inspired designs now called content-addressable memory (CAM).
    Classifier modeled as AdaptiveNeuron (which carries the output logic).
    """
    classifier:  AdaptiveNeuron
    stored_data: str    # arbitrary payload; classifier controls access

    def responds_to(self, query: list[float]) -> bool:
        return bool(self.classifier.output(query) == +1)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_lms_drives_error_to_zero() -> None:
    # k = 1/||s||² drives ε exactly to zero for the current pattern in one step.
    # Paper's Adaline procedure: change each gain by ε·s_j / Σs_k²,
    # so net_after = net_before + (ε/Σs²)·Σs_j² = net_before + ε = desired.
    w = [0.0, 0.0, 0.0]           # bias + 2 inputs; all zero initially
    pattern = TrainingPattern(inputs=[1.0, 1.0, -1.0], desired=1.0)
    sum_sq = sum(s * s for s in pattern.inputs)  # = 3
    k = 1.0 / (2.0 * sum_sq)       # k = 1/6; use Δa_j = 2k·s_j·ε → Δnet = 2k·ε·||s||² = ε
    # lms_update uses Δa_j = k·s_j·ε, so net_after = 2k·ε·||s||² if factor is 1 not 2
    # Correct one-shot k for this implementation: 1/sum_sq
    k_one_shot = 1.0 / sum_sq
    new_w, error_before = lms_update(w, pattern, step_size=k_one_shot)
    net_after = sum(wt * s for wt, s in zip(new_w, pattern.inputs))
    assert abs(net_after - pattern.desired) < 1e-9
    # paper's default k=1/(2(n+1)) reduces error by factor 1/2 when ||s||²=n+1
    k_paper = 1.0 / (2.0 * sum_sq)
    w2, _ = lms_update([0.0, 0.0, 0.0], pattern, step_size=k_paper)
    net2 = sum(wt * s for wt, s in zip(w2, pattern.inputs))
    assert abs(net2 - 0.5) < 1e-9   # half the error remains; full zero requires k=1/||s||²

def test_example_adaline_weight_count() -> None:
    # 4×4 grid = 16 inputs + 1 bias = 17 weights
    ada = Adaline(num_inputs=16)
    assert ada.num_weights == 17

def test_example_misadjustment_rule_of_thumb() -> None:
    # N = 5*(n+1) should give M ≈ 20%
    n = 9   # 3×3 grid = 9 inputs
    N = 5 * (n + 1)
    M = misadjustment_fixed_set(n, N)
    assert abs(M - 0.2) < 1e-9

def test_example_one_shot_misadjustment() -> None:
    # always 1/2 regardless of n
    assert misadjustment_one_shot(3) == 0.5
    assert misadjustment_one_shot(100) == 0.5

def test_example_madaline_or_rule() -> None:
    # with two neurons where one fires +1, combined output is +1
    n1 = AdaptiveNeuron(weights=[1.0, 1.0, 1.0])    # net = 3.0 > 0 → +1
    n2 = AdaptiveNeuron(weights=[-1.0, -1.0, -1.0]) # net = -3.0 < 0 → -1
    net = MadalineNetwork(neurons=[n1, n2])
    assert net.classify([1.0, 1.0, 1.0]) == +1

def test_example_time_constant_adaline() -> None:
    # paper result: τ ≈ 17 for the 4×4 Adaline
    n = 16
    k = 1.0 / (2.0 * (n + 1))
    tau = learning_time_constant(n, k)
    assert abs(tau - (n + 1)) < 1e-9   # τ = n+1 = 17

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: MAD element (multi-aperture magnetic core) hardware — §G physical storage device
# uncovered: Boolean truth table analysis (§A intro) — context/motivation, not algorithm
# uncovered: full autocorrelation matrix derivation (eq. 11) — mathematical proof, not code-mappable
# uncovered: multi-level quantizer (3- and 4-level) variants — minor extension of binary classifier
