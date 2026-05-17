"""
Minsky (1961) — "Steps Toward Artificial Intelligence"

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


# ── Five main problem areas ───────────────────────────────────────────────────
# §Introduction: Minsky divides the problems of heuristic programming into five areas.
# Each area corresponds to a distinct bottleneck in machine problem-solving.

class ProblemArea(str, Enum):
    SEARCH              = "search"
    PATTERN_RECOGNITION = "pattern_recognition"
    LEARNING            = "learning"
    PLANNING            = "planning"
    INDUCTION           = "induction"


# ── I. Search ─────────────────────────────────────────────────────────────────
# §I: Without guidance, exhaustive search is impractical even for simple games.
# Checkers: ~10^40 paths; Chess: ~10^120. Hardware improvements alone are insufficient.

@dataclass(frozen=True)
class SearchSpaceEstimate:
    game:           str
    log10_paths:    float   # order of magnitude of move-tree size
    hardware_note:  str


CHECKERS = SearchSpaceEstimate(
    game="checkers", log10_paths=40.0,
    hardware_note="galaxy of parallel cosmic-ray-clock computers still too slow",
)
CHESS = SearchSpaceEstimate(
    game="chess", log10_paths=120.0,
    hardware_note="beyond any conceivable computation in any finite time",
)


# ── I-A. Heuristic connection ─────────────────────────────────────────────────
# §I-A: A "heuristic connection" is any structure on the search space that links
# heuristically related points. It need not be a metric; just needs to direct
# search toward promising regions. The term is deliberately informal.
#
# Without a heuristic connection, even a good comparator (knowing which of two
# outcomes is better) cannot improve over random search.

@dataclass
class HeuristicConnection:
    """
    Informal relation on the search space that enables directed exploration.
    The key requirement: nearby (related) points tend to share quality.
    Without this, gradient/hill-climbing information is useless.
    """
    name:        str
    description: str
    metric:      bool    # False if only qualitative relation; most useful ones are not metrics


# ── I-B. Hill-climbing ────────────────────────────────────────────────────────
# §I-B: Given a smooth success function E(X1,...,Xk), estimate gradient by local
# sampling and move in direction of steepest ascent. Key virtue: sampling effort
# grows only linearly with number of parameters.
# Key weakness: trapped at local maxima; Mesa phenomenon.

@dataclass
class HillClimber:
    """
    Gradient estimator for a black-box function E(x_1, ..., x_k).
    §I-B: 'the sampling effort grows, in a sense, only linearly with the number of parameters.'
    Real implementations correlate output with each input via added noise (multiple simultaneous optimizer).
    """
    n_params:   int
    step_size:  float
    current:    list[float]   # current parameter vector

    def estimate_gradient(self, eval_fn: object) -> list[float]:
        """Stub: finite-difference gradient estimate. Not fully implemented — not the paper's main point."""
        return [0.0] * self.n_params   # placeholder


# ── I-C. Mesa phenomenon ──────────────────────────────────────────────────────
# §I-C: Many real search spaces are composed mostly of flat "mesas" where small
# parameter changes produce no improvement, with rare steep cliffs.
# Hill-climbing becomes aimless on mesas; requires large steps or different heuristic.

class SearchSpaceTopology(str, Enum):
    SMOOTH    = "smooth"    # gradients are reliable; hill-climbing works well
    MESA      = "mesa"      # mostly flat; occasional sharp change; hill-climbing fails
    RUGGED    = "rugged"    # many local optima; requires restarts or other methods


# ── II. Pattern Recognition ───────────────────────────────────────────────────
# §II: PR provides heuristic connections by classifying situations so appropriate
# methods can be applied. Without realistic classification, no method is choosable.

# ── II-C. Prototype-derived patterns / template matching ─────────────────────
# §II-C: Normalize (fix size/position) then measure distance from templates.
# Weakness: large equivalence class → normalization impractical; no descriptive power.

@dataclass
class Template:
    label:  str
    pixels: list[float]   # flattened pixel array for the prototype


def normalize_and_match(unknown: list[float], templates: list[Template]) -> str:
    """
    §II-C: After normalization, pick template with smallest L2 distance.
    Fails for topologically equivalent but geometrically distorted figures.
    """
    best_label = templates[0].label
    best_dist  = math.inf
    for t in templates:
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(unknown, t.pixels)))
        if dist < best_dist:
            best_dist  = dist
            best_label = t.label
    return best_label


# ── II-D. Property lists / Characters ────────────────────────────────────────
# §II-D: A "property" is a two-valued function (present/absent). N properties
# define up to 2^N subclasses. The binary vector assigned to a figure is its "Character."
# Characters are rudimentary descriptions — richer than single templates.

@dataclass
class Property:
    name:       str
    fn:         object   # callable: figure → bool; stub here

@dataclass
class Character:
    """Binary vector of property values for a figure (§II-D)."""
    values: list[bool]   # one per property in fixed order

    def as_bits(self) -> int:
        """Compact integer representation of the character string."""
        result = 0
        for b in self.values:
            result = (result << 1) | int(b)
        return result


# ── II-E. Invariant properties ────────────────────────────────────────────────
# §II-E: Pitts & McCulloch technique: given group G of transformations,
# define P*(F) = AVERAGE over [F] of P applied to each equivalent figure.
# Result is invariant under G. Practical for 1-D groups; hard for 2-D spatial groups.

def make_invariant_property(base_property_fn: object,
                            equivalence_group: list[object]) -> object:
    """
    §II-E: Construct a transformation-invariant property via averaging.
    P*(F) = AVERAGE { P(T_α(F)) : α ∈ G }
    In practice, integration over a continuous group; here returns a stub.
    """
    def invariant_fn(figure: object) -> float:
        # average P over all equivalent figures — stub
        return 0.0
    return invariant_fn


# ── II-G-1. Bayes network / linear weighting ─────────────────────────────────
# §II-G-1: Given N binary properties and K classes, compute:
#   score_j = φ_j * ∏_{i∈V} p_ij * ∏_{i∉V} q_ij
# where p_ij = P(E_i=1 | F_j), q_ij = 1 - p_ij, φ_j = prior P(F_j).
# Pick class j with highest score (maximum likelihood estimate).
# This is the foundation Minsky identifies beneath the perceptron's operation.

@dataclass
class BayesClassifier:
    """
    §II-G-1: Maximum-likelihood classifier based on independent binary properties.
    Weights p_ij learned by exponential decay averaging (δ close to 1 = slow/reliable;
    close to 0 = fast/noisy).
    """
    n_classes:    int
    n_properties: int
    p:            list[list[float]]   # p[j][i] = P(E_i=1 | F_j)
    phi:          list[float]         # phi[j] = prior P(F_j)

    def predict(self, character: Character) -> int:
        """Return index of most likely class given observed character V."""
        best_j    = 0
        best_score = -math.inf
        for j in range(self.n_classes):
            score = math.log(self.phi[j] + 1e-300)
            for i, present in enumerate(character.values):
                p_ij = self.p[j][i]
                q_ij = 1.0 - p_ij
                score += math.log(p_ij + 1e-300) if present else math.log(q_ij + 1e-300)
            if score > best_score:
                best_score = score
                best_j     = j
        return best_j

    def update_weights(self, j: int, i: int, observed: bool, delta: float = 0.95) -> None:
        """
        §II-G-1: Exponential decay learning rule.
        When joint event (F_j, E_i=1): w_ij += δ*(w_ij + 1) direction.
        δ near 1 = slow learning, low variance; δ near 0 = fast, high variance.
        """
        # simplified: w_ij converges to p_ij in expectation
        target = 1.0 if observed else 0.0
        self.p[j][i] = delta * self.p[j][i] + (1.0 - delta) * target


# ── II-H. Articulate descriptions ─────────────────────────────────────────────
# §II-H: Property lists have a fixed-size information limit; cannot describe
# compound scenes. Solution: recursive (R, L) pair — R=relation, L=list of objects.
# This is the origin of symbolic, compositional scene description.

@dataclass
class SceneDescription:
    """
    §II-H: (R, L) pair where R names a relation and L is an ordered list of
    subexpressions or primitive names. Allows arbitrarily deep descriptions
    from a fixed set of relations and primitives.
    """
    relation:  str
    parts:     list["SceneDescription | str"]   # str = primitive; SceneDescription = compound


def describe_box_scene() -> SceneDescription:
    """
    §II-H example: 'A rectangle contains two subfigures disposed horizontally;
    left part is a rectangle containing a circle above a triangle...'
    """
    inner_left = SceneDescription(
        relation="inside_of",
        parts=[
            "rectangle",
            SceneDescription(relation="above_of", parts=["circle", "triangle"])
        ]
    )
    return SceneDescription(relation="inside_of", parts=["outer_rectangle", inner_left])


# ── III. Learning ─────────────────────────────────────────────────────────────
# §III: Basic learning heuristic: 'first try methods similar to those that worked
# on similar problems.' All simple learning devices are averaging devices.

# ── III-A. Linear reinforcement operators ────────────────────────────────────
# §III-A: Z+ moves p fraction (1-θ) toward 1; Z- moves p fraction (1-θ) toward 0.
# Result is exponentially weighted average of past reinforcement signals:
#   c_{n+1} ≈ Σ θ^{n-i} Z_i / Σ θ^{n-i}
# θ near 1: slow learning, low variance; θ near 0: fast, high variance.

@dataclass
class LinearLearner:
    """
    §III-A: Operant reinforcement model.
    p_n = probability of correct response at trial n.
    Z_n = +1 (reward) or -1 (extinction).
    θ ∈ (0,1) is the memory decay constant.
    """
    theta: float   # decay constant; paper also calls it δ in some contexts
    p:     float   # current probability estimate; starts at 0.5 (indifferent)

    def reward(self) -> None:
        """Z_+: p_{n+1} = θ p_n + (1 - θ)"""
        self.p = self.theta * self.p + (1.0 - self.theta)

    def extinguish(self) -> None:
        """Z_-: p_{n+1} = θ p_n"""
        self.p = self.theta * self.p


# ── III-D. Credit assignment problem ─────────────────────────────────────────
# §III-D: In a complex strategy, many decisions contribute to each outcome.
# 'How can we assign credit for success among the multitude of decisions?'
# Minsky's key insight: credit assignment requires local reinforcement of partial goals
# in a hierarchy — flat reinforcement is insufficient for any non-trivial task.

@dataclass
class CreditAssignmentScheme:
    name:        str
    hierarchical: bool    # True = local partial-goal reinforcement
    flat:         bool    # True = single success/fail signal for whole episode
    notes:        str

FLAT_REINFORCEMENT = CreditAssignmentScheme(
    name="flat global reinforcement",
    hierarchical=False, flat=True,
    notes="Friedberg program: ~1000x slower than chance; each instruction reinforced independently",
)

HIERARCHICAL_REINFORCEMENT = CreditAssignmentScheme(
    name="hierarchical partial-goal reinforcement",
    hierarchical=True, flat=False,
    notes="Newell proposal: each subgoal achieved provides local reinforcement signal",
)


# ── Samuel checkers: expectation reinforcement ─────────────────────────────────
# §III-C: Samuel's novel contribution — 'Delta' signal: difference between static
# evaluation and backed-up evaluation after deeper search. Sign of Delta drives
# reinforcement without playing full games. Also: clever N schedule (16 → 32 → 256).

@dataclass
class SamuelLearner:
    """
    §III-C: Samuel's generalization learning for checkers.
    Static evaluator E(position) vs. backed-up evaluator E'(position).
    delta = E'(pos) - E(pos); used as reinforcement signal for weight update.
    """
    weights:     list[float]        # coefficients of board features
    N:           int = 16           # current averaging window; grows: 16→32→...→256
    max_N:       int = 256

    def update(self, delta: float) -> None:
        """
        §III-C: Adjust weights proportional to delta.
        N schedule prevents early violent fluctuations (uniform average initially)
        then transitions to exponential decay averaging (stability).
        """
        # stub: actual gradient update on feature weights omitted
        if self.N < self.max_N:
            self.N = min(self.N * 2, self.max_N)


# ── IV. Planning ──────────────────────────────────────────────────────────────
# §IV (summary mentioned in paper introduction):
# Planning replaces original search with a smaller, more appropriate exploration
# by analyzing the situation. Minsky argues this produces "fundamental improvement."
# (Full planning section beyond what the extracted content covers in detail.)

@dataclass
class PlanningModel:
    """
    Planning = building an internal model, searching within it, then acting.
    Expectation device P predicts outcomes; evaluation U assesses predicted states.
    §III-C: P is reinforced when actual outcome resembles prediction.
    Bonus: premium on confirmed novel expectations → curiosity-like behaviour.
    """
    evaluator:       str   # device U: assigns good/bad to real or imagined situations
    predictor:       str   # device P: given (situation, action) → predicted next situation
    curiosity_bonus: bool  # extra reinforcement for confirmed novel predictions


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_bayes_net_predict() -> None:
    # §II-G-1: Bayes net with 2 classes, 3 binary properties.
    clf = BayesClassifier(
        n_classes=2, n_properties=3,
        p=[[0.9, 0.1, 0.8],   # class 0
           [0.1, 0.9, 0.2]],  # class 1
        phi=[0.5, 0.5],
    )
    char_0 = Character(values=[True, False, True])    # strongly class-0 pattern
    char_1 = Character(values=[False, True, False])   # strongly class-1 pattern
    assert clf.predict(char_0) == 0
    assert clf.predict(char_1) == 1


def test_example_linear_reinforcement_convergence() -> None:
    # §III-A: After many rewards, p converges toward 1.
    learner = LinearLearner(theta=0.9, p=0.5)
    for _ in range(50):
        learner.reward()
    assert learner.p > 0.99


def test_example_mesa_topology() -> None:
    # §I-C: illustrate that a mesa search space makes hill-climbing fail.
    # In a mesa, small steps yield no improvement; requires large jumps.
    def mesa_function(x: float) -> float:
        return 0.0 if -5.0 < x < 5.0 else 1.0   # flat mesa; cliff at edges
    small_step = mesa_function(0.1) - mesa_function(0.0)
    assert small_step == 0.0   # no gradient on the mesa


def test_example_credit_assignment() -> None:
    # §III-D: verify flat reinforcement is identified as insufficient.
    assert FLAT_REINFORCEMENT.hierarchical is False
    assert HIERARCHICAL_REINFORCEMENT.hierarchical is True


def test_example_articulate_description() -> None:
    # §II-H: recursive (R, L) description allows arbitrarily complex scenes.
    box_scene = describe_box_scene()
    assert box_scene.relation == "inside_of"
    assert isinstance(box_scene.parts[1], SceneDescription)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: §IV Planning — full GPS-style planning methods; paper gives a summary
#            but the extracted section covers mainly search and learning in detail
# uncovered: §V Induction — machine construction of environment models; highly
#            abstract; not illustrated by code without full section text
# uncovered: §II-F Selfridge property generation — stochastic sequence search for
#            new useful properties; referenced but described qualitatively
# uncovered: Minimax game-tree (Samuel §III-C) — backing-up algorithm; tree structure
#            is well-known independently; illustrated in the Samuel dataclass stub
# uncovered: Pandemonium model (Selfridge) — hierarchy of demons for classification;
#            mentioned in §II-G-1 as inspiration for Bayes nets; separate paper
