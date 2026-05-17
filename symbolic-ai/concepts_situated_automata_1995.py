"""
Rosenschein and Kaelbling (1995) — "A Situated View of Representation and Control"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, NamedTuple


# ── Situated Automata: Core Model ─────────────────────────────────────────────
# §2.2.1 (Interaction Model): an agent embedded in an environment is modeled as
# a transducer, not a function-computer. It receives a stream of percepts from
# the environment and generates a stream of actions in return. Both agent and
# environment are automata operating synchronously (alternating turns).
#
# This contrasts with traditional computation: "input → compute → output → halt."
# An embedded agent never halts; it must generate actions at strictly timed intervals.

@dataclass
class Environment:
    """
    Nondeterministic automaton modeling the agent's environment (§3.1).
    S: finite state set; P: percept set (= S in pure-action case);
    A: action set; delta: transition relation (nondeterministic).
    """
    states:  list[str]
    percepts: list[str]
    actions:  list[str]
    init:    set[str]           # possible initial states
    delta:   dict[tuple[str, str], set[str]]  # (state, action) → next states
    out:     dict[str, str]     # state → percept (simplified; full: S → P)

@dataclass
class Agent:
    """
    An automaton generating a mapping from percept streams to action streams
    via internal state (§2.2.1). f = state-update function; g = output function.
    """
    internal_states: list[str]
    init_state:      str
    f: Callable[[str, str], str]    # (old_state, percept) → new_state
    g: Callable[[str, str], str]    # (old_state, percept) → action


# ── Correlational Definition of Information ───────────────────────────────────
# §2.2.2: The key semantic concept — information is defined by correlation, not
# by designer stipulation.
# "When agent x is in state v, it carries the information that φ if and only if
#  whenever it is in state v, φ is true in the world."
#
# This is "objective" semantics: meaning is derived from the correlation between
# the agent's state and the world's state, not from the designer's intention.
# Contrast with traditional AI where the designer stipulates what a symbol means.

@dataclass(frozen=True)
class InformationContent:
    """
    The semantic content of an agent location/state value, defined correlationally.
    A location x carries information φ in state v iff: world satisfies φ whenever x=v.
    """
    location:    str    # the agent's location (wire, register, variable)
    value:       str    # the value of that location
    proposition: str    # the world condition that is always true when location=value


# ── Encoding by Location vs. Encoding by Value ────────────────────────────────
# §2.3.2 (Properties of Representations): two ways to encode information.
#
# By location: a specific bit dedicated to representing one proposition.
#   "If bit 7 is on, there is an obstacle within 2 meters."
#   Efficient (1 bit); but designer must foresee every proposition in advance.
#
# By value: symbolic expressions placed anywhere in uniformly-interpreted memory.
#   "distance(robot, obstacle) < 2"
#   Flexible; but requires indexing/pattern-matching to localize for action.
#
# Trade-off: localization (bringing information to effector bits) is cheap for
# location-encoded info, expensive for value-encoded info.

class EncodingStyle(str, Enum):
    BY_LOCATION = "by_location"
    BY_VALUE    = "by_value"

@dataclass(frozen=True)
class EncodingExample:
    proposition:   str          # what is being represented
    location_form: str          # how it looks as location-encoded
    value_form:    str          # how it looks as value-encoded
    localization_cost: str      # effort needed to bring it to the effector

OBSTACLE_ENCODING = EncodingExample(
    proposition    = "obstacle within 2 meters",
    location_form  = "bit_7 == 1",
    value_form     = "distance(robot, obstacle) < 2  (in symbolic memory)",
    localization_cost = (
        "by_location: O(1) — bit directly connected to effector; "
        "by_value: O(n) indexing + pattern-matching through symbolic store"
    )
)


# ── Pure Action: Goal Regression ──────────────────────────────────────────────
# §3.1: Pure-action stimulus-response agents (no internal state).
# Goal: maintain an invariant G ⊆ S indefinitely.
# Algorithm: iterative goal regression (backward reachability).
# G* = the largest subset of G from which G can be maintained indefinitely.
#
# G0 = G
# G_{n+1} = {g ∈ G_n : ∃a ∀g' s.t. delta(g,a,g') → g' ∈ G_n}
# Stop when G_n = G_{n+1}; return G_n as G*.
#
# Example (§3.1.2): plant-watering robot with 3 plants, moisture levels 0-4.
# G = states where no plant is at moisture 0.
# G* excludes states from which G cannot be maintained forever
#   (e.g., two plants at level 1 — unavoidable death).

def goal_regression(
    states:  list[str],
    goal:    set[str],
    actions: list[str],
    delta:   dict[tuple[str, str], set[str]],
) -> set[str]:
    """
    Compute G* — the set of states from which goal G can be maintained indefinitely.
    §3.1.1 algorithm; halts because G is finite.
    """
    g_n: set[str] = set(goal)
    while True:
        g_next: set[str] = set()
        for g in g_n:
            # check: does there exist an action such that ALL successors stay in g_n?
            for a in actions:
                successors = delta.get((g, a), set())
                if successors and successors.issubset(g_n):
                    g_next.add(g)
                    break
        if g_next == g_n:
            return g_n
        g_n = g_next


# ── Pure Perception: Powerset Automaton ───────────────────────────────────────
# §3.2: Pure-perception agent that tracks environment state without affecting it.
# Optimal tracker: internal states = powerset of environment states.
# State = set of environment states consistent with perceptual history so far.
# Transition: N(σ, p) = {s' | ∃s ∈ σ : delta(s, a, s') ∧ out(s) = p}
#
# Impractical for large state spaces; practical systems use homomorphic
# approximations — sub-lattices of the powerset Boolean algebra.
# These trade completeness for computational tractability, gracefully.

@dataclass
class PowersetTracker:
    """
    Optimal pure-perception agent. Internal state = belief set (σ ∈ 2^S).
    §3.2: "if the agent had states isomorphic to powerset of environment states,
    it could optimally track the environment."
    """
    env:           Environment
    belief_state:  frozenset[str]   # current belief set (subset of env.states)

    def __post_init__(self) -> None:
        self.belief_state = frozenset(self.env.init)

    def update(self, percept: str, action: str) -> None:
        """Bayesian-style belief state update — the powerset automaton transition."""
        new_belief: set[str] = set()
        for s in self.belief_state:
            for s_prime in self.env.delta.get((s, action), set()):
                if self.env.out.get(s, "") == percept:
                    new_belief.add(s_prime)
        self.belief_state = frozenset(new_belief)


# ── Ruler Compilation System ───────────────────────────────────────────────────
# §3.2.1: Ruler synthesizes perceptual machinery from declarative descriptions.
# Input: background theory BnZr (temporal Horn clauses), parameterized propositions.
# Output: initial state vector v_0 and next-state function f.
#
# Key: compile-time reasoning replaces runtime symbolic inference.
# The resulting program has bounded update time — compatible with real-time.
#
# Example (§3.2.2): plant-moisture tracking.
# State: interval [l, h] per plant representing moisture bounds.
# Rules: moisture decreases if not watered; increases to max if watered.
# Ruler generates update function that tightens bounds each time step.

@dataclass
class ParametrizedLocation:
    """
    One component of the perceptual state vector in a Ruler-compiled system.
    Pb(U): proposition parameterized by U (e.g., moisture level of plant).
    """
    name:          str            # e.g., "moisture_plant_0"
    lattice_type:  str            # e.g., "interval [0, max]"
    current_value: tuple[int, int]  # (lower_bound, upper_bound)


@dataclass
class RulerBackgroundTheory:
    """
    Declarative temporal Horn-clause description of environment dynamics (§3.2.1).
    Compiled offline to produce a runtime perceptual update program.
    """
    init_rules:  list[str]   # rules establishing initial bounds (BnZr ⊢ □init Pb(e))
    next_rules:  list[str]   # rules for propagating state (BnZr ⊢ □(Pb(n) → next Pb(n-1)))
    rconj_rules: list[str]   # lattice-join rules for combining multiple constraints

PLANT_MOISTURE_THEORY = RulerBackgroundTheory(
    init_rules  = ["moisture(p, [0, max])"],  # initially unknown: full interval
    next_rules  = [
        "next moisture(p, [l-1, h+1]) :- not_watering(1), moisture(p, [l, h])",    # drying/rain
        "next moisture(p, [max, max]) :- at_plant(p, 1), watering(1)",              # just watered
        "next moisture(p, [l-1, max]) :- moisture(p, [l, h])",                      # unknown action
    ],
    rconj_rules = ["rconj(moisture, intersect_intervals)"],   # combine by intersection
)


# ── Circuit Model of Computation ──────────────────────────────────────────────
# §2.2.3: Agent as a circuit of function gates and delay elements (flip-flops).
# - Function machines: output = f(input); no memory.
# - Delay machines: output_t = input_{t-1}; provide state.
# State vector = values of all delay elements.
# This is digital hardware: wires = locations, gates = function machines,
# flip-flops = delay machines. Any finite-state transduction can be realized.
#
# Insight: complex logical description of what an agent "knows" does NOT require
# complex runtime implementation. A simple and-gate carries information about
# the conjunction of its inputs — without executing any inference rule.

@dataclass(frozen=True)
class CircuitLocation:
    """A wire or register in the agent's circuit (§2.2.3)."""
    name:         str
    current_value: int     # 0 or 1 (generalized to integers for non-binary)

@dataclass
class FunctionGate:
    """Pure function machine: output = f(inputs). No internal state."""
    inputs:  list[str]       # location names
    output:  str             # location name
    fn:      Callable[..., int]  # the gate function (e.g., AND, OR)

@dataclass
class DelayElement:
    """Delay machine: output_t = input_{t-1}. Provides state/memory."""
    input_loc:  str
    output_loc: str
    stored:     int = 0  # current state = value held since last tick


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_goal_regression_plant() -> None:
    # §3.1.2 plant-watering: 3 plants, moisture 0–4; goal = no plant at 0
    # Simplified 1-plant version for illustration
    states  = [str(m) for m in range(5)]  # "0" through "4" = moisture levels
    goal    = {str(m) for m in range(1, 5)}  # G = {1,2,3,4} (plant not dead)
    actions = ["water", "noop"]
    delta: dict[tuple[str, str], set[str]] = {}
    for m in range(1, 5):
        delta[(str(m), "noop")]  = {str(max(0, m-1))}
        delta[(str(m), "water")] = {"4"}
    delta[("0", "noop")]  = {"0"}
    delta[("0", "water")] = {"0"}   # dead plant stays dead
    g_star = goal_regression(states, goal, actions, delta)
    # Moisture level 1 with "water" keeps plant alive; g_star should include "1"
    assert "1" in g_star
    assert "0" not in g_star  # dead plant cannot be recovered


def test_example_powerset_tracker() -> None:
    # Simple 2-state environment; percept reveals parity of moisture
    env = Environment(
        states   = ["dry", "wet"],
        percepts = ["low", "high"],
        actions  = ["water", "noop"],
        init     = {"dry", "wet"},
        delta    = {("dry", "water"): {"wet"}, ("dry", "noop"): {"dry"},
                    ("wet", "water"): {"wet"}, ("wet", "noop"): {"dry"}},
        out      = {"dry": "low", "wet": "high"},
    )
    tracker = PowersetTracker(env=env, belief_state=frozenset())
    assert "dry" in tracker.belief_state or "wet" in tracker.belief_state


def test_example_encoding_styles() -> None:
    # Location encoding: O(1) localization; value encoding: O(n) localization
    ex = OBSTACLE_ENCODING
    assert "O(1)" in ex.localization_cost
    assert "O(n)" in ex.localization_cost


def test_example_ruler_moisture_theory() -> None:
    # Ruler background theory has init, next, and rconj rules
    theory = PLANT_MOISTURE_THEORY
    assert len(theory.init_rules) >= 1
    assert len(theory.next_rules) >= 2   # multiple cases for moisture dynamics
    assert "intersect" in theory.rconj_rules[0]


def test_example_and_gate_carries_information() -> None:
    # Key insight: a simple AND gate carries the conjunction of its inputs' information
    # without executing any explicit inference rule
    gate = FunctionGate(
        inputs = ["sensor_a", "sensor_b"],
        output = "conjunction_output",
        fn     = lambda a, b: a & b,
    )
    # Semantically: if sensor_a carries info that P, sensor_b carries info that Q,
    # then conjunction_output carries info that P ∧ Q — without any reasoning system
    result = gate.fn(1, 1)
    assert result == 1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Gapps (goal-reduction rules compiled to reactive programs) — §3.1.3;
#            a full Gapps compiler implementation is a significant tool; the concept
#            is shown via goal regression above
# uncovered: Percm schema (object tracking with labeled graphs) — §3.2.3;
#            a complex data structure for tracking objects and their spatial relations;
#            described at length but would need a full graph implementation
# uncovered: epistemic logic formalization (K operator, positive/negative introspection) —
#            §2.3.1; the mathematical proof that correlational semantics maps to
#            epistemic logic; better grasped from the prose + logic literature
# uncovered: partially observable Markov decision processes (POMDP) — §3.3 final;
#            the paper notes POMDPs as theoretically well-founded for stochastic domains
#            but computationally intractable; covered in separate literature
