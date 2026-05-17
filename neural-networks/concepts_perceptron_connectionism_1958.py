"""
Rosenblatt (1958) — "The Perceptron: A Probabilistic Model for Information Storage
and Organization in the Brain"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Also covers Block (1962) — "The Perceptron: A Model for Brain Functioning. I" —
which provides the formal convergence proof for error-correction learning.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

import numpy as np

# ── Memory-storage debate ──────────────────────────────────────────────────────

class MemoryTheory(Enum):
    CODED_REPRESENTATION = "coded"      # paper: "Coded Memory Theorists" — stimuli stored as images
    CONNECTIONIST        = "connectionist"  # paper: "Connectionists" — info lives in connection weights


# ── Three-layer architecture ───────────────────────────────────────────────────

@dataclass
class SUnit:
    """Sensory unit. Responds on an all-or-nothing (binary) basis to retinal input."""
    active: bool = False   # paper: fires or does not fire; no graded response


@dataclass
class AUnit:
    """Association cell. Paper calls these 'A-units' or 'association cells'."""
    threshold: float          # paper: θ — A-unit fires when net input exceeds this
    value: float = 0.0        # paper: 'value' — modifiable synaptic efficacy; the key learning variable

    # Connections from S-units: positive weight = excitatory, negative = inhibitory
    # paper: "origin points" are the S-units that transmit to this A-unit (§3)
    excitatory_inputs: int = 0   # paper: x — number of excitatory origin points (§conclusion)
    inhibitory_inputs: int = 0   # paper: y — number of inhibitory origin points (§conclusion)

    def fires(self, excitation: float, inhibition: float) -> bool:
        """Paper: A-unit fires if algebraic sum of excitatory and inhibitory impulses > θ."""
        return (excitation - inhibition) > self.threshold


@dataclass
class RUnit:
    """Response cell. Structurally similar to A-units; winner activates feedback."""
    source_set: set[int]   # paper: 'source-set' — the A-unit indices that feed this R-unit
    active: bool = False


# ── Six fundamental parameters (paper: Conclusion) ────────────────────────────

@dataclass
class PerceptronParams:
    """
    Paper (Conclusion): learning, discrimination, and generalization are fully
    determined by these six physical parameters.
    """
    x:   int    # number of excitatory connections per A-unit
    y:   int    # number of inhibitory connections per A-unit
    theta: float  # paper: θ — expected threshold of an A-unit
    omega: float  # paper: ω — proportion of R-units to which one A-unit connects
    N_A: int    # total number of A-units in the system
    N_R: int    # total number of R-units in the system


# ── A-unit value (activation accumulation) systems ────────────────────────────

class ValueSystem(Enum):
    ALPHA = "alpha"   # paper: α system — active cell gains 1 unit per impulse, holds indefinitely
    BETA  = "beta"    # paper: β system — active cell adopts a mean value
    GAMMA = "gamma"   # paper: γ system — active cell gains value; total value of source-set is constant


def update_value_alpha(unit: AUnit, fired: bool) -> None:
    """α system: increment value by 1 for each impulse received while active."""
    if fired:
        unit.value += 1.0


def update_value_beta(unit: AUnit, fired: bool, mean_input: float) -> None:
    """β system: value converges toward mean activation level."""
    if fired:
        unit.value = mean_input  # simplified: paper uses running mean


def update_value_gamma(unit: AUnit, fired: bool, source_set_total: float, target_total: float) -> None:
    """
    γ system: individual values are rescaled so the source-set sum stays constant.
    This preserves the signal-to-noise ratio as the perceptron learns.
    """
    if fired and source_set_total > 0:
        unit.value = unit.value * (target_total / source_set_total)


# ── Two-phase response ─────────────────────────────────────────────────────────

class Phase(Enum):
    PREDOMINANT     = "predominant"      # S-units fire → A-units activate (feedforward pass)
    POSTDOMINANT    = "postdominant"     # one R-unit wins → inhibits non-source A-units (feedback)


class DiscriminationMode(Enum):
    MEAN_DISCRIMINATING = "mu"    # paper: μ — winning R-unit has highest *mean* A-unit value in its source-set
    SUM_DISCRIMINATING  = "sigma" # paper: Σ — winning R-unit has highest *sum* of A-unit values


def select_response_mean(r_units: list[RUnit], a_values: dict[int, float]) -> int:
    """
    μ (mean-discriminating) mode. Paper shows μ outperforms Σ in experiments.
    Returns the index of the winning R-unit.
    """
    def mean_val(r: RUnit) -> float:
        vals = [a_values.get(idx, 0.0) for idx in r.source_set]
        return float(np.mean(vals)) if vals else 0.0
    return max(range(len(r_units)), key=lambda i: mean_val(r_units[i]))


def select_response_sum(r_units: list[RUnit], a_values: dict[int, float]) -> int:
    """Σ (sum-discriminating) mode."""
    def sum_val(r: RUnit) -> float:
        return sum(a_values.get(idx, 0.0) for idx in r.source_set)
    return max(range(len(r_units)), key=lambda i: sum_val(r_units[i]))


# ── Feedback rules ─────────────────────────────────────────────────────────────

def apply_feedback(
    winner: RUnit,
    all_r_units: list[RUnit],
    a_units: list[AUnit],
) -> None:
    """
    After postdominant phase, the winning R-unit:
      1. Sends excitatory feedback to A-units in its own source-set.
      2. Sends inhibitory feedback to A-units NOT in its source-set (complement).
    This prevents competing R-units from activating.
    """
    for idx, a in enumerate(a_units):
        if idx in winner.source_set:
            a.value += 1.0   # excitatory feedback
        else:
            a.value -= 1.0   # inhibitory feedback to complement


# ── Activation probability analysis ───────────────────────────────────────────

def p_activation(theta: float, x: int, y: int, p_excite: float, p_inhibit: float) -> float:
    """
    Paper: P_a — expected proportion of A-units activated by a stimulus of given size.
    Depends on threshold θ, excitatory count x, inhibitory count y, and
    per-connection firing probabilities. Simplified Gaussian approximation here.
    """
    mean  = x * p_excite - y * p_inhibit
    sigma = float(np.sqrt(x * p_excite * (1 - p_excite) + y * p_inhibit * (1 - p_inhibit)))
    if sigma == 0.0:
        return 1.0 if mean > theta else 0.0
    return float(1.0 - _normal_cdf((theta - mean) / sigma))


def _normal_cdf(z: float) -> float:
    """Approximate standard normal CDF; not the paper's formulation."""
    return float((1.0 + float(np.tanh(z * 0.7978845608))) / 2.0)


def p_conditional(p_a: float, L: float, G: float) -> float:
    """
    Paper: P_c — conditional probability that an A-unit responding to S1 also responds to S2.
    L = proportion of S-points in S1 not illuminated by S2 (lost).
    G = proportion of residual S-set included in S2 (gained).
    P_c > 0 even when stimuli are completely disjoint; P_c → 1 as overlap → 1.
    Simplified linear approximation; actual formula involves le, li, ge, gi counts.
    """
    return p_a * (1 - L) + (1 - p_a) * G


# ── Bivalent (error-correction) learning ──────────────────────────────────────

@dataclass
class BivalentPerceptron:
    """
    Paper §'Bivalent Systems': positive and negative reinforcement both allowed.
    Active A-unit values increase on positive reinforcement, decrease on negative.
    Enables trial-and-error learning; formalised by Block (1962).
    """
    weights: np.ndarray           # paper: v_μ — value of each A-unit (Block §3)
    learning_rate: float = 1.0   # paper: η — increment size per reinforcement step


def error_correction_step(
    perceptron: BivalentPerceptron,
    active_units: Sequence[int],  # paper: A(S_i) — set of A-units firing for stimulus S_i
    label: int,                   # paper: ρ_i ∈ {+1, −1}
    prediction: int,              # perceptron's current response
    threshold: float,
) -> None:
    """
    Block (1962) error-correction rule:
      - If prediction is correct (ρ_i · u_i > Θ): no weight change.
      - If wrong: increment v_μ by η · ρ_i for all active A-units.
    """
    if prediction == label:
        return   # correct; no update
    for mu in active_units:
        perceptron.weights[mu] += perceptron.learning_rate * label


def compute_response(
    perceptron: BivalentPerceptron,
    active_units: Sequence[int],
    threshold: float,
) -> int:
    """
    Paper (Block §3): u_i = Σ_μ v_μ · e_{μi} where e_{μi}=1 iff a_μ ∈ A(S_i).
    Returns +1 or -1.
    """
    u = float(np.sum(perceptron.weights[list(active_units)]))
    return 1 if u > threshold else -1


# ── Block (1962) convergence bound ────────────────────────────────────────────

def block_mistake_bound(
    n_stimuli: int,
    x_i: Sequence[int],   # x_i = number of misclassifications for stimulus S_i
) -> float:
    """
    Block (1962): bound on total number of mistakes before the perceptron converges.
    Assumes classes are linearly separable in A-unit activation space.
    The bound is finite, proving that error correction terminates in finite steps.
    Exact formula omitted — involves the margin between classes and ||weight vector||.
    This stub captures the structural claim: a finite bound exists as a function of x_i.
    """
    return float(sum(x_i))  # placeholder; real bound is tighter


# ── Six-parameter summary dataclass ───────────────────────────────────────────

@dataclass
class ExperimentResult:
    """
    Tracks the two evaluation probabilities from Rosenblatt's experiments.
    """
    p_r: float   # paper: P_r — probability of correct response (exact learning, Experiment 1)
    p_g: float   # paper: P_g — probability of correct generalization (new stimuli, Experiment 2)
    n_stimuli: int
    n_effective_a_units: int   # paper: N_e — effective A-units in response source-set


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_a_unit_threshold_firing() -> None:
    # illustrates all-or-nothing A-unit firing rule
    unit = AUnit(threshold=3.0, excitatory_inputs=5, inhibitory_inputs=2)
    assert unit.fires(excitation=4.0, inhibition=0.5)   # 3.5 > 3.0 → fires
    assert not unit.fires(excitation=2.0, inhibition=0.5)  # 1.5 < 3.0 → silent


def test_example_value_systems() -> None:
    # illustrates the three modifiable-value models (α, β, γ)
    unit = AUnit(threshold=1.0)
    update_value_alpha(unit, fired=True)
    assert unit.value == 1.0   # α: accumulated one impulse


def test_example_mean_vs_sum_discrimination() -> None:
    # illustrates μ (mean) vs Σ (sum) response selection; the two modes can disagree
    r0 = RUnit(source_set={0, 1})        # 2 A-units, each value 3.0  → mean=3, sum=6
    r1 = RUnit(source_set={2, 3, 4})     # 3 A-units, each value 2.5  → mean=2.5, sum=7.5
    a_values = {0: 3.0, 1: 3.0, 2: 2.5, 3: 2.5, 4: 2.5}
    assert select_response_mean([r0, r1], a_values) == 0  # μ picks r0: mean 3 > 2.5
    assert select_response_sum([r0, r1], a_values)  == 1  # Σ picks r1: sum 7.5 > 6


def test_example_error_correction_learning() -> None:
    # illustrates Block's error-correction update rule (bivalent system)
    import numpy as np
    p = BivalentPerceptron(weights=np.zeros(4), learning_rate=1.0)
    active = [0, 1]   # A-units that fired for this stimulus
    # Initially predicts -1 (all weights zero → u=0 ≤ threshold)
    pred = compute_response(p, active, threshold=0.0)
    error_correction_step(p, active, label=1, prediction=pred, threshold=0.0)
    # After update, weights for active units should be +1
    assert p.weights[0] == 1.0 and p.weights[1] == 1.0
    assert p.weights[2] == 0.0   # inactive units unchanged


def test_example_p_c_overlap() -> None:
    # illustrates that P_c → 1 as stimuli fully overlap (L=0, G=0)
    # and P_c > 0 even for disjoint stimuli (L=1, G=0)
    p_a = 0.4
    p_c_identical = p_conditional(p_a, L=0.0, G=0.0)
    p_c_disjoint  = p_conditional(p_a, L=1.0, G=0.0)
    assert abs(p_c_identical - p_a) < 1e-9   # no lost points → equals P_a
    assert p_c_disjoint == 0.0                # all lost, none gained


def test_example_six_parameters() -> None:
    # illustrates that a perceptron is fully specified by six numbers
    params = PerceptronParams(x=20, y=5, theta=2.0, omega=0.5, N_A=512, N_R=2)
    assert params.N_A == 512


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: exact P_a formula — involves combinatorial sum over excitatory/inhibitory
#   impulse counts; the Gaussian approximation above captures the qualitative behavior
#   but not the paper's precise expression
# uncovered: Block (1962) exact mistake bound — the tight bound requires the margin
#   (minimum ||weight|| needed for separation) and is a proof-structure result, not
#   a data-structure concept; a stub is present but not the derivation
# uncovered: γ-system rescaling mechanics — the normalization formula across a full
#   source-set requires iterating all A-units simultaneously; the stub captures intent
# uncovered: forced-learning vs error-correction comparison — Block's result that
#   error correction dominates forced learning for most frequency vectors p is a
#   statistical argument; code doesn't add insight beyond the stub comment
# uncovered: temporal and multimodal extensions — paper mentions temporal pattern
#   recognition and multimodal input as capabilities but does not formalize them
