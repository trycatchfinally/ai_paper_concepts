"""
Block (1962) — "The Perceptron: A Model for Brain Functioning. I"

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
import math


# ── Motivation: structure vs. function ────────────────────────────────────────
# §1: For most organs (heart, lungs, etc.) we understand both structure and function.
# For the brain, the gap is of a "higher order": we know structure (neurons) but
# not how structure produces higher functions (learning, recognition, memory).
# The perceptron is a model chosen for structural similarity to the brain.


# ── Simple perceptron model ────────────────────────────────────────────────────
# §Analysis of a simple perceptron:
#   N_s = sensory units, N_a = associator units
#   s_σ = sensory unit; a_μ = associator unit
#   C_σμ ∈ {0, 1} = connection from s_σ to a_μ (random, fixed for simple model)
#   S_i = stimulus (set of active sensory units)

@dataclass(frozen=True)
class SimplePerceptronDims:
    """Structural parameters of the simple perceptron (§Analysis)."""
    N_s: int   # number of sensory units
    N_a: int   # number of associator units
    # Note: Mark I hardware had 400 photosensors (20×20 retina), 512 associators, 8 R-units


@dataclass
class SimplePerceptron:
    """
    Simple perceptron with fixed (non-learning) connections C_σμ ∈ {0,1}.
    §Analysis: C_σμ does not change, so A(S_i) is constant per stimulus.
    Signal arriving at a_μ when S_i applied: α_μ[i] = Σ_{s_σ ∈ S_i} C_σμ
    Total signal at response unit: u = Σ_μ v_μ * e_μi
    where e_μi = 1 if a_μ ∈ A(S_i), else 0.
    """
    dims:        SimplePerceptronDims
    connections: list[list[int]]    # connections[σ][μ] ∈ {0,1}; shape N_s × N_a
    weights:     list[float]        # v_μ per associator; modifiable during learning
    threshold:   float              # Θ ∈ R+; response if u > Θ

    def signal_at_associator(self, stimulus: set[int], mu: int) -> int:
        """α_μ[i] = number of active sensory units wired to a_μ."""
        return sum(self.connections[sigma][mu]
                   for sigma in stimulus
                   if sigma < self.dims.N_s)

    def active_associators(self, stimulus: set[int]) -> set[int]:
        """A(S_i) = {a_μ : α_μ[i] > 0} — the set of active associators for stimulus S_i."""
        return {mu for mu in range(self.dims.N_a)
                if self.signal_at_associator(stimulus, mu) > 0}

    def response(self, stimulus: set[int], rho: int) -> bool:
        """
        §Discrimination: perceptron predicts correctly if ρ_i * u_i > Θ.
        ρ_i ∈ {+1, -1} is the correct label.
        u_i = Σ_μ v_μ * e_μi (sum over active associators).
        """
        active = self.active_associators(stimulus)
        u_i = sum(self.weights[mu] for mu in active)
        return (rho * u_i) > self.threshold


# ── Linear separability ───────────────────────────────────────────────────────
# §Structure and Function → Discrimination:
# Classification can be learned *exactly* iff a hyperplane in N_a-dimensional
# weight space can separate the positive from negative examples.
# If not linearly separable, the perceptron cannot converge to perfect accuracy.
# This limitation later motivated Minsky & Papert's critique (1969).

@dataclass
class LinearSeparabilityCheck:
    """
    Conceptual check: is the classification problem linearly separable?
    In N_a-dimensional space, the decision boundary is: Σ v_μ e_μi = Θ.
    This is a hyperplane; all class-1 points must be on one side.
    """
    n_dims:    int            # = N_a (number of associator units)
    separable: Optional[bool] # None = unknown; True/False = determined analytically

    def note(self) -> str:
        if self.separable is True:
            return "Hyperplane exists; convergence theorem guarantees learning."
        if self.separable is False:
            return "No hyperplane exists; perceptron cannot converge to zero error."
        return "Linear separability unknown; must be checked for specific dataset."


# ── Perceptron Convergence Theorem ───────────────────────────────────────────
# §Discrimination — Learning by Error Correction:
# For linearly separable problems, error-correcting learning converges in finite steps.
# Bound on number of mistakes: M ≤ (something involving the gap/margin and weight norms).
# The key rule: if correct, do nothing; if wrong, increment v_μ by η*ρ_i for active units.
# Inactive units are untouched.

@dataclass
class ErrorCorrectionStep:
    """
    Single step of the error-correcting perceptron learning rule (§Discrimination).
    'If it works, don't change it' — the no-op on correct responses is essential.
    Block shows forced learning (update regardless of response) does NOT guarantee convergence.
    """
    stimulus_index:   int
    active_mu_set:    set[int]   # A(S_i): associators active for this stimulus
    correct_label:    int        # ρ_i ∈ {+1, -1}
    predicted_label:  int        # sign of u_i * ρ_i
    eta:              float      # learning rate (η); paper uses η * ρ_i increment

    @property
    def was_error(self) -> bool:
        """True if perceptron mis-classified the stimulus."""
        return self.predicted_label != self.correct_label


def apply_error_correction(weights: list[float], step: ErrorCorrectionStep) -> list[float]:
    """
    §Discrimination — error correction: update weights for active associators on error only.
    'If it works, don't change it' — correct responses leave weights unchanged.
    Convergence theorem guarantees finite bound on total mistakes when classes are separable.
    """
    if not step.was_error:
        return weights   # no update
    new_weights = weights[:]
    for mu in step.active_mu_set:
        new_weights[mu] += step.eta * step.correct_label   # η * ρ_i increment
    return new_weights


# ── Forced learning vs. error correction ──────────────────────────────────────
# §Forced Learning: weights updated regardless of response.
# Block's result: forced learning does NOT guarantee convergence to correct
# classification even when error correction would; corrective learning is strictly better.

class LearningRule(str, Enum):
    ERROR_CORRECTION = "error_correction"   # update only on mistake; converges (separable case)
    FORCED           = "forced"             # update always; does not guarantee convergence


@dataclass
class LearningRuleComparison:
    rule:        LearningRule
    converges:   bool     # for separable problems
    update_freq: str      # "on error only" vs. "every trial"
    notes:       str


ERROR_CORRECTION_RULE = LearningRuleComparison(
    rule=LearningRule.ERROR_CORRECTION,
    converges=True,
    update_freq="on error only",
    notes="'If it works, don't change it.' As accuracy improves, updates become rarer (slow late convergence).",
)

FORCED_RULE = LearningRuleComparison(
    rule=LearningRule.FORCED,
    converges=False,
    update_freq="every trial regardless of response",
    notes="Block shows: if corrective learning works, forced learning works for some frequency vectors but not all.",
)


# ── Generalisation ────────────────────────────────────────────────────────────
# §Generalisation: simple perceptron generalises because stimuli from the same class
# share more active associators than stimuli from different classes.
# Inputs that overlap heavily with correctly classified training inputs are classified similarly.
# Paper notes several generalisation mechanisms: correlation (this paper), prototypes (Knapp/Anderson),
# attractor basins (Amari, Hopfield — later work).

@dataclass
class GeneralisationAnalysis:
    """
    §Generalisation: explains why the perceptron responds correctly to unseen stimuli
    drawn from the same class.
    Key: within-class overlap > cross-class overlap → weights align with class structure.
    """
    within_class_overlap: float   # expected fraction of shared active associators within class
    cross_class_overlap:  float   # expected fraction of shared active associators across classes
    generalises:          bool    # True if within > cross (sufficient condition)

    def expected_generalisation(self) -> str:
        if self.generalises:
            return "Above-chance generalisation expected; correct response on novel stimuli."
        return "Generalisation not guaranteed; classes may be indistinguishable."


# ── Brain structure analogy ────────────────────────────────────────────────────
# §3-5: Gross brain anatomy and neuron doctrine.
# Elsasser quote (§5): 'a small number of basic components repeated over and over again.
# All the complexity lies in the innumerable interconnections, not in the variety of components.'
# This matches the perceptron's design philosophy: simple neurons + random rich connectivity.

@dataclass
class BrainAnalogy:
    """
    Maps perceptron components to neurobiological concepts.
    The brain-structure problem: how does structure produce higher function?
    The perceptron is a testable model, not a claim the brain works exactly this way.
    """
    s_unit_analog:  str   # = "sensory (afferent) neuron; stimulated by external events"
    a_unit_analog:  str   # = "internuncial neuron; receives and transmits within brain"
    r_unit_analog:  str   # = "motor (efferent) neuron; produces observable response"
    memory_analog:  str   # = "synaptic weight change; no dedicated storage organ needed"
    complexity_src: str   # = "interconnection pattern; not variety of components"


PERCEPTRON_BRAIN_MAP = BrainAnalogy(
    s_unit_analog  = "afferent sensory neuron (photoreceptor, pressure capsule, etc.)",
    a_unit_analog  = "internuncial neuron; many-to-many random connections; threshold device",
    r_unit_analog  = "efferent motor neuron; final classification; triggers observable response",
    memory_analog  = "weight v_μ on each synapse; no separate storage organ; distributed in fine structure",
    complexity_src = "number of interconnections (~10^10 neurons, each contacting thousands); not component variety",
)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_active_associators() -> None:
    # Illustrate A(S_i) computation: which associators fire for a given stimulus.
    dims = SimplePerceptronDims(N_s=4, N_a=3)
    # connections[σ][μ]: s0→a0, s0→a1, s1→a0, s2→a2, s3→a1
    connections = [
        [1, 1, 0],  # s0 → a0, a1
        [1, 0, 0],  # s1 → a0
        [0, 0, 1],  # s2 → a2
        [0, 1, 0],  # s3 → a1
    ]
    weights = [0.0, 0.0, 0.0]
    sp = SimplePerceptron(dims=dims, connections=connections, weights=weights, threshold=0.5)
    active = sp.active_associators(stimulus={0, 1})   # s0 and s1 active
    assert active == {0, 1}   # a0 gets signal from both; a1 gets signal from s0


def test_example_error_correction_no_update_on_correct() -> None:
    # §Forced Learning / Error Correction: correct responses must not change weights.
    weights = [1.0, -0.5, 2.0]
    step_correct = ErrorCorrectionStep(
        stimulus_index=0,
        active_mu_set={0, 2},
        correct_label=1,
        predicted_label=1,   # correct → no error
        eta=0.1,
    )
    new_weights = apply_error_correction(weights, step_correct)
    assert new_weights == weights   # unchanged


def test_example_error_correction_updates_on_mistake() -> None:
    # §Discrimination: on error, increment active-unit weights by η * ρ_i.
    weights = [0.0, 0.0, 0.0]
    step_error = ErrorCorrectionStep(
        stimulus_index=0,
        active_mu_set={0, 2},
        correct_label=1,
        predicted_label=-1,  # wrong → error
        eta=0.1,
    )
    new_weights = apply_error_correction(weights, step_error)
    assert new_weights[0] > 0.0    # incremented
    assert new_weights[1] == 0.0   # inactive, unchanged
    assert new_weights[2] > 0.0    # incremented


def test_example_generalisation_condition() -> None:
    # §Generalisation: within-class overlap must exceed cross-class overlap.
    analysis = GeneralisationAnalysis(
        within_class_overlap=0.7,
        cross_class_overlap=0.2,
        generalises=True,
    )
    assert analysis.generalises
    assert analysis.within_class_overlap > analysis.cross_class_overlap


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal proof of the Perceptron Convergence Theorem (§Discrimination) —
#            Block's proof uses a geometric argument about the angle between weight
#            vector and ideal solution vector; better read from the paper directly
# uncovered: Block, Knight & Rosenblatt (1962) four-layer series-coupled perceptron —
#            analysed with differential equations; capable of temporal sequence learning;
#            referenced by Block as immediately following paper; separate work
# uncovered: Widrow-Hoff (LMS) rule comparison — mentioned as an alternative that
#            avoids the late-convergence slowdown; separate paper (1960)
# uncovered: brain physiology sections §3-5 (electrode stimulation maps, neuron
#            anatomy) — historical context, not computational structure
