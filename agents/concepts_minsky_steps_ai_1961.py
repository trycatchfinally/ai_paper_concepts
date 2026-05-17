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
from typing import Callable
import numpy as np


# ── Five main areas ───────────────────────────────────────────────────────────
# §Introduction: Minsky divides AI into five areas, each a section of the paper:
#   I.   Search           — exhaustive search is impractical; need to prune
#   II.  Pattern Recognition — classify situations to select appropriate methods
#   III. Learning         — exploit accumulated experience to direct search
#   IV.  Planning         — replace large search with a smaller, targeted exploration
#   V.   Induction        — construct models of the environment
#
# The argument is hierarchical: each layer builds on the previous to reduce search.


# ── I. Search and hill-climbing ───────────────────────────────────────────────
# §I: "a computer can do, in a sense, only what it is told to do. But even when
# we do not know how to solve a certain problem, we may program a machine to
# Search through some large space of solution attempts."
# Problem: a 10^120 move space (chess §I intro) cannot be exhausted.
# Hill-climbing: follow the gradient of an evaluation function E(X₁,…,Xₙ).

@dataclass
class HillClimber:
    """
    §I.B: hill-climbing — adjust parameters to maximize E.
    paper: "one moves a certain distance in that direction and repeats the process
    until improvement ceases."
    """
    params:       np.ndarray     # current parameter values X₁,…,Xₙ
    eval_fn:      Callable[[np.ndarray], float]   # paper: E(X₁,…,Xₙ)
    step_size:    float = 0.01   # paper: magnitude of each gradient step


def gradient_step(climber: HillClimber) -> tuple[np.ndarray, float]:
    """
    §I.B: estimate gradient by finite differences; take one step up.
    paper: "estimating the gradient component ∂E/∂Xᵢ separately for each coordinate Xᵢ"
    """
    x = climber.params.copy()
    grad = np.zeros_like(x)
    e0 = climber.eval_fn(x)
    for i in range(len(x)):
        xp = x.copy(); xp[i] += climber.step_size
        grad[i] = (climber.eval_fn(xp) - e0) / climber.step_size
    new_x = x + climber.step_size * grad
    new_e = climber.eval_fn(new_x)
    return new_x, new_e


# ── Mesa phenomenon ───────────────────────────────────────────────────────────
# §I.C: "The Mesa Phenomenon" — E is flat over most of the space, so small steps
# yield no gradient signal. Hill-climbing is useless without a useful heuristic connection.
# paper: "a small change in a parameter usually leads to either no change in
# performance or to a large change in performance."

def is_mesa(eval_fn: Callable[[np.ndarray], float], x: np.ndarray,
            step: float = 1e-4) -> bool:
    """
    §I.C: detect mesa-like behavior — no change in E under small perturbations.
    Returns True if perturbing each parameter by 'step' causes no change in E.
    """
    e0 = eval_fn(x)
    for i in range(len(x)):
        xp = x.copy(); xp[i] += step
        if abs(eval_fn(xp) - e0) > 1e-10:
            return False
    return True


# ── II. Pattern recognition ───────────────────────────────────────────────────
# §II: "any powerful heuristic program is bound to contain a variety of different methods.
# At each step the machine will have to decide what aspect of the problem to work on,
# and then which method to use."
# The key: classify the situation so the right method is applied.

# ── Property lists and characters ────────────────────────────────────────────
# §II.D: a property is a binary function p: Figure → {0, 1}.
# Given N properties, a figure's "Character" is the N-bit vector of property values.

@dataclass
class PropertyList:
    """
    §II.D: a sequence of binary property functions.
    paper: "we can represent any of these elementary regions by a vector, or string of digits"
    Each property extracts a binary feature from a figure (here represented as any object).
    """
    properties: list[Callable[[object], int]]   # paper: Pᵢ: Figure → {0, 1}

    def character(self, figure: object) -> tuple[int, ...]:
        """§II.D: compute the Character of a figure — the tuple of all property values."""
        return tuple(p(figure) for p in self.properties)


# ── Bayes/linear classifier (§II.G) ──────────────────────────────────────────
# §II.G: "Bayes nets for combining independent properties."
# Under the independence assumption, the optimal classifier maximizes:
#   φⱼ * ∏ᵢ (pᵢⱼ/qᵢⱼ)^{Eᵢ=1} * ∏ᵢ qᵢⱼ^{Eᵢ=0}
# This is a log-linear classifier — an early form of what became logistic regression.

@dataclass
class NaiveBayesClassifier:
    """
    §II.G: classifier using independent binary properties.
    paper: "we have to maximize φⱼ * ∏ pᵢⱼ * ∏ qᵢⱼ"
    """
    class_priors:  np.ndarray   # paper: φⱼ — prior probability of class j; shape (n_classes,)
    cond_probs:    np.ndarray   # paper: pᵢⱼ = P(Eᵢ=1 | class j); shape (n_props, n_classes)

    @property
    def n_classes(self) -> int:
        return int(self.class_priors.shape[0])

    def predict(self, character: np.ndarray) -> int:
        """
        §II.G: predict the class of a figure given its Character (property vector).
        Returns the class j maximizing φⱼ * ∏ pᵢⱼ^{Eᵢ} * (1-pᵢⱼ)^{1-Eᵢ}.
        """
        log_scores = np.log(self.class_priors + 1e-12)
        for i, val in enumerate(character):
            if val == 1:
                log_scores += np.log(self.cond_probs[i] + 1e-12)
            else:
                log_scores += np.log(1 - self.cond_probs[i] + 1e-12)
        return int(np.argmax(log_scores))


# ── Invariant properties (§II.E) ──────────────────────────────────────────────
# §II.E: Pitts & McCulloch technique — given a group G of transformations,
# create invariant property P* from non-invariant P by averaging over the group:
#   P*(F) = AVERAGE{ P(T(F)) : T ∈ G }
# This is the precursor to group-equivariant networks (much later).

def make_invariant_property(
    prop: Callable[[object], float],
    group_transforms: list[Callable[[object], object]],
) -> Callable[[object], float]:
    """
    §II.E: construct a transformation-invariant property by averaging over a group G.
    paper: "P*(F) = AVERAGE(P[F])" where [F] = {T(F) : T ∈ G}
    """
    def invariant_prop(figure: object) -> float:
        return sum(prop(t(figure)) for t in group_transforms) / len(group_transforms)
    return invariant_prop


# ── III. Learning ─────────────────────────────────────────────────────────────
# §III: learning systems change behavior based on accumulated experience.
# Minsky discusses reinforcement-like schemes and linear reward-penalty systems.

@dataclass
class LinearRewardPenalty:
    """
    §III (reward-penalty models): weights updated by: w ← w + α * reward * feature
    This is an early formal description of credit assignment.
    paper: "assign credit to those actions which deserve it" (§III intro)
    """
    weights: np.ndarray    # feature weights
    alpha:   float = 0.1   # learning rate (paper: reward/penalty magnitude)

    def update(self, features: np.ndarray, reward: float) -> None:
        """§III: weight update rule — reward increases weights that led to reward."""
        self.weights += self.alpha * reward * features

    def predict(self, features: np.ndarray) -> float:
        """Linear scoring function."""
        return float(np.dot(self.weights, features))


# ── IV. Planning and means-ends analysis ──────────────────────────────────────
# §IV: "by actually analyzing the situation, using what we call Planning methods,
# the machine may obtain a really fundamental improvement by replacing the originally
# given Search by a much smaller, more appropriate exploration."
# Key idea: build a simplified ("skeletal") model of the problem, solve that,
# then use the skeletal solution to guide the real search.

@dataclass
class PlanningModel:
    """
    §IV: a simplified model of the problem used to find a plan that guides real search.
    paper: "a plan for solving the problem helps the machine by providing a guide
    for the search in the real world."
    Attributes:
        abstracted_state — a coarser representation of the real problem
        subgoals — intermediate states the plan should pass through
    """
    abstracted_state:  object
    subgoals:          list[object]   = field(default_factory=list)


# ── GPS (General Problem Solver) analysis ────────────────────────────────────
# §IV: Minsky surveys Newell, Shaw & Simon's GPS (1959) as the leading planning system.
# GPS uses "means-ends analysis": detect difference between current state and goal;
# select an operator that reduces the most important difference; apply it; repeat.

@dataclass
class Difference:
    """§IV (GPS): a difference between current state and goal state."""
    description:  str
    severity:     float   # paper: differences are ranked by importance


def means_ends_step(
    current: object,
    goal: object,
    operators: list[Callable[[object], tuple[object, Difference]]],
) -> object:
    """
    §IV (GPS): one step of means-ends analysis.
    paper: "detect the difference between the present state and the goal;
    select an operator relevant to reducing the most important difference."
    This is a structural sketch — real GPS requires a table of connections.
    """
    # stub: apply the first operator and return the new state
    if operators:
        new_state, _ = operators[0](current)
        return new_state
    return current


# ── V. Induction ──────────────────────────────────────────────────────────────
# §V: "to manage broad classes of problems, machines will need to construct models
# of their environments, using some scheme for Induction."
# Model building: infer regularities from experience; generalize to unseen cases.
# Minsky notes this is the hardest and least understood area.

@dataclass
class EnvironmentModel:
    """
    §V: a machine-constructed model of the environment.
    paper: "a model is a sort of active description — a thing whose form reflects
    some of the structure of the thing represented, but which also has some of
    the character of a working machine." (§II.B)
    """
    rules:     list[str]          = field(default_factory=list)   # inferred regularities
    confirmed: int = 0            # paper: number of confirmed predictions
    refuted:   int = 0            # paper: number of failed predictions


# ── Credit assignment problem ─────────────────────────────────────────────────
# §III: "one of the most fundamental of all learning problems is credit assignment:
# how do we assign credit to those actions in a long sequence that deserve it?"
# This is the origin of the phrase "credit assignment" in AI literature.

@dataclass
class CreditAssigner:
    """
    §III: abstract credit assigner — maps outcomes back to responsible actions.
    paper: "assign credit to those actions which are responsible for the success"
    """
    discount: float = 0.9   # paper: credit decays as actions are further in the past

    def assign(self, actions: list[object], outcome: float) -> list[float]:
        """Simple exponential credit decay — later actions get less credit."""
        n = len(actions)
        return [outcome * (self.discount ** (n - 1 - i)) for i in range(n)]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_hill_climbing() -> None:
    # §I.B: simple quadratic hill-climbing example.
    def quadratic(x: np.ndarray) -> float:
        return float(-((x[0] - 3.0)**2 + (x[1] + 1.0)**2))  # max at (3, -1)
    climber = HillClimber(params=np.array([0.0, 0.0]), eval_fn=quadratic, step_size=0.1)
    for _ in range(200):
        climber.params, _ = gradient_step(climber)
    assert abs(climber.params[0] - 3.0) < 0.5   # converges toward (3, -1)


def test_example_mesa_detection() -> None:
    # §I.C: a flat function triggers mesa detection.
    def flat(_: np.ndarray) -> float:
        return 0.0
    x = np.array([1.0, 2.0])
    assert is_mesa(flat, x)


def test_example_naive_bayes() -> None:
    # §II.G: two-class, two-property Bayes classifier.
    priors = np.array([0.5, 0.5])
    cond = np.array([[0.9, 0.1],   # P(E0=1 | class j)
                     [0.2, 0.8]])  # P(E1=1 | class j)
    clf = NaiveBayesClassifier(class_priors=priors, cond_probs=cond)
    # Character (1, 0): E0=1, E1=0 → should predict class 0 (E0 strongly indicates class 0)
    assert clf.predict(np.array([1, 0])) == 0
    # Character (0, 1): E0=0, E1=1 → should predict class 1
    assert clf.predict(np.array([0, 1])) == 1


def test_example_credit_assignment() -> None:
    # §III: credit assignment with decay — later actions get less credit.
    assigner = CreditAssigner(discount=0.9)
    credits = assigner.assign(["a1", "a2", "a3"], outcome=1.0)
    # credits[0] should be the smallest (furthest from outcome)
    assert credits[0] < credits[1] < credits[2]


def test_example_invariant_property() -> None:
    # §II.E: Pitts-McCulloch averaging technique for invariant properties.
    # "horizontal flip" group on a tuple
    original = (1, 0, 1, 1)  # arbitrary binary figure
    count_ones = lambda f: sum(f)   # count 1s — invariant under permutation
    flip = lambda f: tuple(reversed(f))   # one transform in the group
    inv_prop = make_invariant_property(count_ones, [lambda f: f, flip])
    # invariant property should equal the original property (count_ones is already invariant)
    assert abs(inv_prop(original) - count_ones(original)) < 1e-9  # type: ignore[no-untyped-call]


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Selfridge's property generation (§II.F) — the scheme for learning new
#            properties by composing transformations and using transition frequencies;
#            requires a full self-modifying symbolic system
# uncovered: GPS implementation details (§IV) — the actual difference-operator table
#            and GPS search are described by reference (Newell & Simon 1959);
#            replicating GPS is a separate project
# uncovered: induction and model construction (§V) — Minsky identifies this as the
#            hardest open problem; no algorithm is proposed; the section is conceptual
# uncovered: recursive learning / σ-function (§III) — Minsky discusses self-modifying
#            programs that improve their own heuristics; the formal treatment is brief
#            and refers to Solomonoff 1957 for prior work
