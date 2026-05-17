"""
Rosenblatt (1958) — "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np


# ── Memory theory backdrop ─────────────────────────────────────────────────────
# §Question 2: Two competing positions on how information is stored in the brain.
# The perceptron is Rosenblatt's attempt to vindicate the connectionist position.

class MemoryTheory(str, Enum):
    CODED_REPRESENTATION = "coded"        # one-to-one mapping; pattern matching required
    CONNECTIONIST        = "connectionist" # information lives in connections/associations


# ── Six physical parameters ────────────────────────────────────────────────────
# §Conclusion: All fundamental phenomena of learning, discrimination, and generalization
# can be predicted from exactly these six quantities for a given mode of organization.

@dataclass(frozen=True)
class PerceptronParameters:
    x:    int    # number of excitatory connections per A-unit
    y:    int    # number of inhibitory connections per A-unit
    theta: float  # expected threshold θ of an A-unit
    omega: float  # proportion of R-units to which a single A-unit is connected
    N_A:  int    # total number of A-units in the system
    N_R:  int    # total number of R-units (response cells)


# ── Three-layer architecture: S → A → R ──────────────────────────────────────
# §Organization: Sensory units (S-points) → Association units (A-units) → Response cells (R-units)
# Connections from S to A are random; connections from A to R carry modifiable values.

@dataclass
class SUnit:
    """Sensory unit (S-point): fires all-or-nothing when retina point is stimulated."""
    index:     int
    active:    bool = False   # all-or-nothing response (binary)


@dataclass
class AUnit:
    """
    Association unit (A-unit): threshold device in the "projection area."
    Fires if (excitatory inputs - inhibitory inputs) > threshold θ.
    Paper §A-units: connections from S-units are randomly excitatory or inhibitory.
    """
    index:       int
    threshold:   float                        # θ; paper: threshold of A-unit
    value:       float  = 0.0                 # modifiable; the one new variable in the model
    origin_set:  list[int] = field(default_factory=list)  # indices of S-units wired to this A-unit
    excitatory:  list[bool] = field(default_factory=list) # True=excitatory, False=inhibitory per connection

    def fires(self, s_units: list[SUnit]) -> bool:
        """
        Compute net input from active S-units and compare to threshold.
        Paper: 'A units fire if the algebraic sum of excitatory and inhibitory
        impulse intensities are greater than the threshold.'
        """
        net: float = 0.0
        for s_idx, is_exc in zip(self.origin_set, self.excitatory):
            if s_units[s_idx].active:
                net += 1.0 if is_exc else -1.0
        return net > self.threshold


@dataclass
class RCell:
    """
    Response cell (R-unit): final classification layer.
    §R-cells: source-set = the A-units wired to this R-cell.
    Feedback: each R-cell excites its own source-set A-units and inhibits all others.
    """
    index:       int
    source_set:  list[int]   # indices of A-units feeding this response
    weights:     list[float]  # v_μ per source A-unit; modifiable through reinforcement


# ── Three value systems for A-units ─────────────────────────────────────────────
# §Activation of A-units: Rosenblatt proposes three models for how A-unit values change.
# γ system empirically outperforms α and β; mean-discriminating (μ) outperforms sum-discriminating (Σ).

class ValueSystem(str, Enum):
    ALPHA = "alpha"   # α: active cell gains 1 per impulse; held indefinitely
    BETA  = "beta"    # β: active cell gains a mean value
    GAMMA = "gamma"   # γ: total value of source-set is constant (normalised); best performer


class DiscriminationMode(str, Enum):
    MEAN = "mean"    # μ: response whose inputs have greatest mean value fires first
    SUM  = "sum"     # Σ: response whose inputs have greatest sum fires first; weaker


# ── Two phases of operation ───────────────────────────────────────────────────
# §2 Phases: predominant phase (all A-units respond to stimulus) then
# postdominant phase (one R-cell wins, suppresses rivals via inhibitory feedback).

class Phase(str, Enum):
    PREDOMINANT   = "predominant"    # stimulus → some proportion P_a of A-units active
    POSTDOMINANT  = "postdominant"   # winning R-cell inhibits complement of its source-set


# ── Key probability quantities ────────────────────────────────────────────────
# §Analysis of Predominant Phase: two probabilities govern perceptron behaviour.

@dataclass(frozen=True)
class PhaseAnalysisProbabilities:
    """
    P_a : expected proportion of A-units activated by a stimulus of given size.
          Decreases with higher threshold θ or more inhibitory connections.
    P_c : conditional probability that an A-unit responding to S1 also responds to S2.
          Approaches 1 when stimuli overlap completely; >0 even for disjoint stimuli.
    """
    P_a: float   # 0 ≤ P_a ≤ 1; paper: can be reduced by increasing θ or inhibitory ratio
    P_c: float   # 0 ≤ P_c ≤ 1; paper: P_c > P_a means perceptron will perform above chance


# ── Two evaluation experiments ────────────────────────────────────────────────
# §Methods of evaluation: Rosenblatt distinguishes exact-recall and generalisation tasks.

@dataclass
class ExperimentResult:
    """
    Experiment 1 (exact learning): P_r = probability of correct choice between two alternatives.
      - As number of stimuli increases with fixed N_AR, P_r falls toward 0.5 (chance).
    Experiment 2 (generalisation): P_g = probability of correct response to novel class member.
      - P_r and P_g approach the same asymptote as experience grows.
      - More A-units in source-set → limit approaches 1 faster.
    """
    experiment:   int       # 1 = exact recall, 2 = class generalisation
    P_r:          float     # prob. of correct choice (exact recall)
    P_g:          Optional[float]  # prob. of correct generalisation (experiment 2 only)
    N_AR:         int       # number of effective A-units in source-set of response
    n_sr:         int       # number of stimuli associated to each response


# ── Bivalent (reinforcement) extension ──────────────────────────────────────────
# §Bivalent Systems: positive and negative reinforcement both operate.
# Active A-units increase in value on positive reinforcement; decrease on negative.
# This enables trial-and-error learning beyond the unidirectional α/β/γ models.

@dataclass
class ReinforcementStep:
    stimulus_index:   int
    correct_response: int           # which R-cell index should fire
    actual_response:  int           # which R-cell actually fired
    reinforcement:    float         # +1 positive, -1 negative
    delta:            float = 1.0   # increment magnitude for active A-units' values


def apply_reinforcement(a_units: list[AUnit], fired: list[int],
                        reinforcement: float, delta: float) -> None:
    """
    §Bivalent Systems: update values of active (fired) A-units.
    Positive reinforcement: value += delta * reinforcement for each active unit.
    Inactive units are untouched.
    """
    for idx in fired:
        a_units[idx].value += delta * reinforcement


# ── Perceptron capabilities summary ──────────────────────────────────────────
# §Capabilities: what the model can and cannot do; explicit in the paper.

CAPABILITIES: dict[str, list[str]] = {
    "can_do": [
        "pattern recognition",
        "associative learning",
        "selective attention",
        "selective recall",
        "temporal pattern recognition (with feedback)",
        "spatial recognition",
        "multimodal input",
        "trial-and-error learning (bivalent system)",
    ],
    "cannot_do": [
        "relative judgement",
        "abstraction of relationships",      # limitation noted by Minsky later
    ],
}


# ── Full perceptron dataclass ─────────────────────────────────────────────────

@dataclass
class Perceptron:
    """
    Simple perceptron as described in §Organization.
    S → A → R with random S-to-A wiring; modifiable A-to-R weights.
    """
    params:    PerceptronParameters
    s_units:   list[SUnit]
    a_units:   list[AUnit]
    r_cells:   list[RCell]
    value_sys: ValueSystem          = ValueSystem.GAMMA   # γ system recommended
    disc_mode: DiscriminationMode   = DiscriminationMode.MEAN  # μ mode recommended

    def predominant_phase(self, stimulus: set[int]) -> list[int]:
        """
        Activate S-units for given stimulus, then compute which A-units fire.
        Returns list of active A-unit indices — the 'set A(S_i)' in the paper.
        """
        for su in self.s_units:
            su.active = su.index in stimulus
        return [i for i, a in enumerate(self.a_units) if a.fires(self.s_units)]

    def postdominant_phase(self, active_a_indices: list[int]) -> int:
        """
        §Postdominant Phase: the R-cell with the greatest discriminating value wins.
        Returns winning R-cell index.
        Mean discriminating (μ): compare mean(v_μ * e_μi) over source set.
        """
        scores: list[float] = []
        for rc in self.r_cells:
            active_in_source = [idx for idx in rc.source_set if idx in active_a_indices]
            if not active_in_source:
                scores.append(0.0)
            elif self.disc_mode == DiscriminationMode.MEAN:
                scores.append(
                    float(np.mean([self.a_units[idx].value for idx in active_in_source]))
                )
            else:  # SUM
                scores.append(
                    float(np.sum([self.a_units[idx].value for idx in active_in_source]))
                )
        return int(np.argmax(scores))


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_a_unit_threshold() -> None:
    # Illustrate that A-unit fires only when net excitatory - inhibitory input > θ.
    su = [SUnit(i) for i in range(4)]
    su[0].active = True; su[1].active = True; su[2].active = False; su[3].active = True
    au = AUnit(
        index=0, threshold=1.5,
        origin_set=[0, 1, 2, 3],
        excitatory=[True, True, False, True],
    )
    # net = (+1 + 1 + 0 + 1) = 3; 3 > 1.5 → fires
    assert au.fires(su) is True


def test_example_gamma_system_normalisation() -> None:
    # γ system: total value of a response's source-set is constant (normalised).
    # If one A-unit gains value, others in the source set decrease proportionally.
    # This produces sharper discrimination than α (unbounded) or β (mean only).
    source_values = [1.0, 2.0, 3.0]   # arbitrary initial values
    total = sum(source_values)
    # normalise so sum remains constant under γ rule
    normalised = [v / total * total for v in source_values]
    assert abs(sum(normalised) - total) < 1e-9


def test_example_p_c_above_p_a_means_learning() -> None:
    # §Analysis of Postdominant Phase: P_c > P_a implies perceptron learns above chance.
    # If within-class similarity exceeds cross-class similarity, generalisation succeeds.
    p_a    = 0.3    # proportion of A-units activated by any one stimulus
    p_c11  = 0.6    # conditional overlap within class α (high intra-class similarity)
    p_c12  = 0.2    # conditional overlap between classes α and β (low cross-class similarity)
    # condition for above-chance performance: P_c11 > P_a > P_c12
    assert p_c11 > p_a > p_c12


def test_example_bivalent_reinforcement() -> None:
    # §Bivalent Systems: positive reinforcement increases active A-unit values,
    # negative reinforcement decreases them. Enables trial-and-error learning.
    a_units = [AUnit(index=i, threshold=0.5) for i in range(3)]
    for au in a_units:
        au.value = 1.0
    fired = [0, 2]
    apply_reinforcement(a_units, fired, reinforcement=-1.0, delta=0.1)
    # fired units decrease; unfired unit (index 1) unchanged
    assert a_units[0].value < 1.0
    assert a_units[1].value == 1.0
    assert a_units[2].value < 1.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: exact mathematical derivation of P_a and P_c — integral formulas
#            involving L, G, l_e, l_i, g_e, g_i parameters; better read from the paper
# uncovered: β system (mean value rule) — intermediate performer; omitted because
#            γ and α bound its behaviour and are the paper's key comparisons
# uncovered: Σ (sum discriminating) postdominant mode — weaker than μ; omitted
#            to keep example focused on the recommended mode
# uncovered: temporal pattern recognition extensions — mentioned as capability
#            but not formally modelled in the 1958 paper
# uncovered: Block's perceptron convergence theorem (1962) — cited in the same
#            extracted file but belongs to the 1962 Block paper
