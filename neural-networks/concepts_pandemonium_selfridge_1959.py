"""
Selfridge, O. G. (1959). Pandemonium: A Paradigm for Learning.
Proceedings of the Symposium on Mechanisation of Thought Processes, HMSO, London.

NOTE: Learning artifact — illustrates the Pandemonium architecture through
typed, runnable Python. Not a faithful re-implementation of the IBM 704
Fortran code; the goal is to make the conceptual structure legible.
"""
# fmt: off

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, NamedTuple


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class Duration(NamedTuple):
    """A single mark or space duration from manually-keyed Morse code.

    Selfridge's Morse example used alternating mark/space durations as the
    raw signal fed to data demons at the bottom of the hierarchy.
    """
    value: float          # raw duration length (arbitrary units)
    is_mark: bool         # True = mark, False = space


@dataclass
class SubDemon:
    """Computational demon — extracts one feature from a sequence of durations.

    Selfridge called these the 'computing subdemons'.  Each implements one of
    several 'operational functions' (equality, comparison, max, running mean,
    etc.) over some subset of the data demons.  Its output is a soft, non-
    binary real value in [0, 1].
    """
    name: str
    fn: Callable[[list[Duration]], float]
    worth: float = 0.0   # set by the cognitive level; drives selection


@dataclass
class CognitiveDemon:
    """Cognitive demon — weighs subdemon outputs and produces a 'shriek'.

    One cognitive demon per pattern class (e.g., 'dot' and 'dash').
    Its shriek is a weighted sum of all subdemon outputs; the decision demon
    selects the loudest shriek.
    """
    label: str                           # e.g. "dot" or "dash"
    weights: list[float]                 # one weight per subdemon
    score_history: list[float] = field(default_factory=list)

    def shriek(self, subdemon_outputs: list[float]) -> float:
        """Weighted sum of subdemon outputs — the 'loudness' of this class."""
        assert len(self.weights) == len(subdemon_outputs)
        return sum(w * o for w, o in zip(self.weights, subdemon_outputs))


class Decision(NamedTuple):
    """Output of the decision demon — the chosen class label and confidence."""
    label: str
    loudest_shriek: float
    second_loudest: float

    @property
    def margin(self) -> float:
        """Gap between winner and runner-up — proxy for confidence."""
        return self.loudest_shriek - self.second_loudest


# ---------------------------------------------------------------------------
# Operational functions (Selfridge's functional vocabulary for subdemons)
# ---------------------------------------------------------------------------

def op_equality(a: float, b: float, tolerance: float = 0.1) -> float:
    """Soft equality: degree to which a ≈ b.

    Selfridge's '=' operational function.  Returns 1 when a == b, decays
    smoothly toward 0 as |a - b| grows.
    """
    diff = abs(a - b)
    return math.exp(-(diff / max(tolerance, 1e-9)) ** 2)


def op_greater(a: float, b: float, scale: float = 1.0) -> float:
    """Soft 'a > b': degree to which a exceeds b.

    Selfridge's '>' operational function.  Sigmoid-shaped; output is in [0,1].
    """
    return 1.0 / (1.0 + math.exp(-(a - b) / max(scale, 1e-9)))


def op_less(a: float, b: float, scale: float = 1.0) -> float:
    """Soft 'a < b' — complement of op_greater."""
    return op_greater(b, a, scale)


def op_max_of(values: list[float]) -> float:
    """Degree to which the first value is the maximum of a set.

    Selfridge's 'max' function — used in the Morse demo to check whether
    the current mark duration is the largest in a local window.
    """
    if not values:
        return 0.0
    first = values[0]
    rest_max = max(values[1:], default=first)
    # soft: how much does first dominate?
    return op_greater(first, rest_max)


def op_tracking_mean(
    current: float,
    previous_mean: float,
    alpha: float = 0.1,
) -> float:
    """Exponential tracking mean: N(c) = c·x + (1−c)·N_prev.

    Selfridge's 'μ' family of functions.  Computes a running estimate of the
    'normal' duration so the system can judge relative length.
    """
    return alpha * current + (1.0 - alpha) * previous_mean


# ---------------------------------------------------------------------------
# The Pandemonium proper
# ---------------------------------------------------------------------------

@dataclass
class Pandemonium:
    """Four-level architecture: data → subdemons → cognitive demons → decision.

    Levels (bottom to top):
      1. Data demons    — store/pass raw durations (represented as the input list)
      2. SubDemons      — compute features (soft, real-valued)
      3. CognitiveDemons— weigh features to produce a 'shriek' per class
      4. Decision demon — selects the loudest shriek as the answer
    """
    subdemons: list[SubDemon]
    cognitive_demons: list[CognitiveDemon]

    def _subdemon_outputs(self, data: list[Duration]) -> list[float]:
        return [sd.fn(data) for sd in self.subdemons]

    def decide(self, data: list[Duration]) -> Decision:
        """Run a pattern through all levels and return the decision demon output."""
        outputs = self._subdemon_outputs(data)
        shrieks = {cd.label: cd.shriek(outputs) for cd in self.cognitive_demons}
        sorted_labels = sorted(shrieks, key=lambda k: shrieks[k], reverse=True)
        winner = sorted_labels[0]
        runner_up_shriek = shrieks[sorted_labels[1]] if len(sorted_labels) > 1 else 0.0
        return Decision(
            label=winner,
            loudest_shriek=shrieks[winner],
            second_loudest=runner_up_shriek,
        )

    # ------------------------------------------------------------------
    # Feature weighting: hill-climbing on the weight vector
    # ------------------------------------------------------------------

    def hill_climb_step(
        self,
        training_data: list[tuple[list[Duration], str]],
        step_size: float = 0.05,
        rng: random.Random | None = None,
    ) -> float:
        """Take one random step in weight space; keep it only if score improves.

        Selfridge's first hill-climbing technique (fig. 5): from the current
        point, take a small random step; if it improves the score, accept it;
        otherwise retrace.  Returns the new score.
        """
        rng = rng or random.Random()

        before = self._score(training_data)

        # Perturb weights for every cognitive demon by a small random delta
        old_weights = [list(cd.weights) for cd in self.cognitive_demons]
        for cd in self.cognitive_demons:
            cd.weights = [
                w + rng.gauss(0, step_size) for w in cd.weights
            ]

        after = self._score(training_data)
        if after < before:
            # Retrace
            for cd, ow in zip(self.cognitive_demons, old_weights):
                cd.weights = ow
            return before
        return after

    def _score(self, training_data: list[tuple[list[Duration], str]]) -> float:
        """Fraction of training examples correctly classified."""
        if not training_data:
            return 0.0
        correct = sum(
            1 for data, label in training_data if self.decide(data).label == label
        )
        return correct / len(training_data)

    # ------------------------------------------------------------------
    # Subdemon worth and selection
    # ------------------------------------------------------------------

    def compute_subdemon_worths(self) -> None:
        """Assign worth W_i = Σ_j |w_ij| to each subdemon.

        Selfridge defined worth as the sum of the absolute weights that
        cognitive demons assign to the subdemon.  High-worth subdemons have
        outsized influence on decisions.
        """
        n = len(self.subdemons)
        for i, sd in enumerate(self.subdemons):
            sd.worth = sum(abs(cd.weights[i]) for cd in self.cognitive_demons)

    def prune_low_worth_subdemons(self, threshold: float = 0.01) -> list[str]:
        """Remove subdemons whose worth falls below threshold.

        Returns names of pruned subdemons.  After pruning, cognitive demon
        weight vectors are shortened to match.
        """
        self.compute_subdemon_worths()
        keep_indices = [i for i, sd in enumerate(self.subdemons) if sd.worth >= threshold]
        pruned = [sd.name for i, sd in enumerate(self.subdemons) if sd.worth < threshold]

        self.subdemons = [self.subdemons[i] for i in keep_indices]
        for cd in self.cognitive_demons:
            cd.weights = [cd.weights[i] for i in keep_indices]
        return pruned

    # ------------------------------------------------------------------
    # Unsupervised confidence proxy
    # ------------------------------------------------------------------

    def confidence(self, data: list[Duration]) -> float:
        """Margin between loudest and second-loudest shriek.

        Selfridge's unsupervised heuristic: when one cognitive demon far
        outshines the rest the decision is probably correct, so the margin
        is a proxy for self-monitored performance without a human teacher.
        """
        return self.decide(data).margin


# ---------------------------------------------------------------------------
# Subdemon conjugation (binary combination operations, Table 1)
# ---------------------------------------------------------------------------

CONJUGATION_OPS: dict[str, Callable[[float, float], float]] = {
    "AND":      lambda a, b: a * b,
    "OR":       lambda a, b: a + b - a * b,
    "A_NOT_B":  lambda a, b: a * (1.0 - b),
    "B_NOT_A":  lambda a, b: b * (1.0 - a),
    "XOR":      lambda a, b: a + b - 2 * a * b,
    "NAND":     lambda a, b: 1.0 - a * b,
    "NOR":      lambda a, b: 1.0 - (a + b - a * b),
    "XNOR":     lambda a, b: 1.0 - (a + b - 2 * a * b),
    "A_IMPL_B": lambda a, b: 1.0 - a + a * b,
    "B_IMPL_A": lambda a, b: 1.0 - b + a * b,
}
"""Ten non-trivial binary functions from Selfridge's Table 1.

Conjugation generates new subdemons by combining two existing ones with one
of these operators — the 'continuous analogue' of logical connectives.
"""


def conjugate(
    sd_a: SubDemon,
    sd_b: SubDemon,
    op_name: str,
    new_name: str | None = None,
) -> SubDemon:
    """Create a new subdemon that combines two existing ones.

    Selfridge called this 'conjugation': it provides logical variety and lets
    the system build longer, more complex feature detectors from simple parts.
    """
    op = CONJUGATION_OPS[op_name]
    name = new_name or f"({sd_a.name} {op_name} {sd_b.name})"

    def combined_fn(data: list[Duration]) -> float:
        return op(sd_a.fn(data), sd_b.fn(data))

    return SubDemon(name=name, fn=combined_fn)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def _make_morse_pandemonium(rng: random.Random) -> Pandemonium:
    """Construct a minimal Morse dot/dash pandemonium for testing."""
    # Two simple subdemons: one fires when current mark is short,
    # one fires when it is long relative to a reference of 0.5.
    def short_mark(data: list[Duration]) -> float:
        marks = [d.value for d in data if d.is_mark]
        if not marks:
            return 0.5
        return op_less(marks[0], 0.5)

    def long_mark(data: list[Duration]) -> float:
        marks = [d.value for d in data if d.is_mark]
        if not marks:
            return 0.5
        return op_greater(marks[0], 0.5)

    subdemons = [
        SubDemon("short_mark", short_mark),
        SubDemon("long_mark",  long_mark),
    ]
    n = len(subdemons)
    dot_demon  = CognitiveDemon("dot",  [rng.uniform(0.4, 0.6) for _ in range(n)])
    dash_demon = CognitiveDemon("dash", [rng.uniform(0.4, 0.6) for _ in range(n)])
    return Pandemonium(subdemons=subdemons, cognitive_demons=[dot_demon, dash_demon])


def test_example_decision_demon_picks_loudest_shriek() -> None:
    """Decision demon selects the cognitive demon with the highest weighted sum."""
    rng = random.Random(42)
    pan = _make_morse_pandemonium(rng)

    # A short mark (value 0.2) should look like a dot
    dot_data  = [Duration(value=0.2, is_mark=True)]
    # A long mark (value 0.9) should look like a dash
    dash_data = [Duration(value=0.9, is_mark=True)]

    # Force known weights so the test is deterministic
    pan.cognitive_demons[0].weights = [0.9, 0.1]  # dot: prefers short_mark
    pan.cognitive_demons[1].weights = [0.1, 0.9]  # dash: prefers long_mark

    dot_decision  = pan.decide(dot_data)
    dash_decision = pan.decide(dash_data)

    assert dot_decision.label  == "dot",  f"Expected dot, got {dot_decision.label}"
    assert dash_decision.label == "dash", f"Expected dash, got {dash_decision.label}"
    assert dot_decision.margin  > 0
    assert dash_decision.margin > 0


def test_example_hill_climbing_improves_score() -> None:
    """Repeated hill-climbing steps on training data must not decrease score.

    Selfridge's core claim: small random weight perturbations, kept only when
    they improve accuracy, drive the system toward better classification.
    The retracing rule guarantees monotone non-decrease; starting from a slightly
    biased weight vector ensures we are already on the right 'foothills'.
    """
    rng = random.Random(0)
    pan = _make_morse_pandemonium(rng)

    # Start from a slightly biased (but not perfect) initial point so the
    # hill-climber has gradient to exploit from the first step.
    pan.cognitive_demons[0].weights = [0.6, 0.4]   # dot leans toward short_mark
    pan.cognitive_demons[1].weights = [0.4, 0.6]   # dash leans toward long_mark

    # Ground-truth training set: short mark → dot, long mark → dash
    training: list[tuple[list[Duration], str]] = [
        ([Duration(0.1, True)], "dot"),
        ([Duration(0.2, True)], "dot"),
        ([Duration(0.8, True)], "dash"),
        ([Duration(0.9, True)], "dash"),
    ]

    scores: list[float] = [pan._score(training)]
    for _ in range(500):
        s = pan.hill_climb_step(training, step_size=0.1, rng=rng)
        scores.append(s)

    # Score must be non-decreasing (the retracing rule guarantees this)
    for i in range(1, len(scores)):
        assert scores[i] >= scores[i - 1] - 1e-9, (
            f"Score regressed at step {i}: {scores[i-1]:.3f} → {scores[i]:.3f}"
        )

    # With enough steps from a reasonable starting point, perfect classification
    # should be reached on this tiny separable dataset.
    assert scores[-1] == 1.0, f"Expected 1.0 accuracy, got {scores[-1]:.3f}"


def test_example_subdemon_worth_and_pruning() -> None:
    """Low-worth subdemons are pruned; high-worth ones survive.

    Selfridge's worth metric W_i = Σ_j |w_ij| ranks subdemons by their
    influence on all cognitive demons combined.
    """
    rng = random.Random(7)
    pan = _make_morse_pandemonium(rng)

    # Manually set: short_mark has high weight, long_mark has near-zero weight
    pan.cognitive_demons[0].weights = [0.95, 0.01]
    pan.cognitive_demons[1].weights = [0.90, 0.02]

    pan.compute_subdemon_worths()
    worths = {sd.name: sd.worth for sd in pan.subdemons}
    assert worths["short_mark"] > worths["long_mark"]

    pruned = pan.prune_low_worth_subdemons(threshold=0.1)
    assert "long_mark" in pruned
    assert "short_mark" not in pruned
    assert len(pan.subdemons) == 1
    # Cognitive demon weight vectors shrink to match
    for cd in pan.cognitive_demons:
        assert len(cd.weights) == 1


def test_example_conjugation_builds_new_subdemon() -> None:
    """Conjugation combines two subdemons with a binary operator (Table 1).

    The AND conjugation fires only when both parent features are simultaneously
    present — Selfridge's mechanism for composing complex feature detectors.
    """
    def always_high(_: list[Duration]) -> float:
        return 0.9

    def always_low(_: list[Duration]) -> float:
        return 0.2

    sd_high = SubDemon("high", always_high)
    sd_low  = SubDemon("low",  always_low)

    data: list[Duration] = []  # content doesn't matter for fixed functions

    and_sd  = conjugate(sd_high, sd_low, "AND")
    or_sd   = conjugate(sd_high, sd_low, "OR")
    xnor_sd = conjugate(sd_high, sd_low, "XNOR")

    # AND should be small (0.9 × 0.2 = 0.18)
    assert abs(and_sd.fn(data) - 0.18) < 1e-9, and_sd.fn(data)
    # OR should be large
    assert or_sd.fn(data) > 0.9
    # XNOR between very different values should be close to 0
    assert xnor_sd.fn(data) < 0.5


def test_example_unsupervised_confidence_proxy() -> None:
    """High margin ↔ confident decision; low margin ↔ ambiguous decision.

    Selfridge proposed that the margin between the loudest and second-loudest
    shriek can serve as a self-monitored score when no human teacher is present.
    """
    rng = random.Random(3)
    pan = _make_morse_pandemonium(rng)

    # Strongly biased weights → high confidence
    pan.cognitive_demons[0].weights = [0.99, 0.01]
    pan.cognitive_demons[1].weights = [0.01, 0.99]

    clear_dot  = [Duration(0.1, True)]
    clear_dash = [Duration(0.9, True)]

    # Equal weights → low confidence (ambiguous)
    pan_ambig = _make_morse_pandemonium(rng)
    pan_ambig.cognitive_demons[0].weights = [0.5, 0.5]
    pan_ambig.cognitive_demons[1].weights = [0.5, 0.5]

    conf_clear = pan.confidence(clear_dot)
    conf_ambig = pan_ambig.confidence(clear_dot)

    assert conf_clear > conf_ambig, (
        f"Clear classification should be more confident: {conf_clear:.3f} vs {conf_ambig:.3f}"
    )


def test_example_operational_functions() -> None:
    """Soft equality, comparison, and tracking mean behave as described."""
    # op_equality: identical values → 1.0
    assert abs(op_equality(0.5, 0.5) - 1.0) < 1e-9
    # op_equality: very different values → near 0
    assert op_equality(0.0, 10.0) < 0.01

    # op_greater: a > b → > 0.5
    assert op_greater(0.8, 0.2) > 0.5
    assert op_less(0.2, 0.8) > 0.5

    # op_max_of: first element dominates → high output
    assert op_max_of([1.0, 0.1, 0.1]) > 0.5
    # first element loses → low output
    assert op_max_of([0.1, 1.0, 0.9]) < 0.5

    # Tracking mean moves toward current value
    m0 = 0.5
    m1 = op_tracking_mean(current=1.0, previous_mean=m0, alpha=0.1)
    assert m0 < m1 < 1.0


# ── Uncovered ──
# - Full 150-subdemon Morse pandemonium as described in the paper
# - Mutated fission: random parameter mutation within a canonical subdemon form
#   (requires a subdemon grammar / DSL, not attempted here)
# - Population-level natural selection across multiple pandemoniums (evolutionary
#   extension briefly described by Selfridge)
# - Stochastic vs. determinate hill-climbing distinction raised by Price in discussion
# - Context-sensitive Morse decoding (Selfridge noted ≥10 letters of context needed)
# - Control adaptation: meta-demons that adjust the hill-climber and subdemon
#   selector themselves (level-4 self-modification)
