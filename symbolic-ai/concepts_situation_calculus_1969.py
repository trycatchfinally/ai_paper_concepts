"""
McCarthy and Hayes (1969) — "Some Philosophical Problems from the Standpoint of
Artificial Intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Sequence


# ── Adequacy levels for world representations (§2.3) ──────────────────────────

class RepresentationAdequacy(Enum):
    METAPHYSICAL      = auto()  # world *could* have this form without contradicting relevant facts
    EPISTEMOLOGICAL   = auto()  # can practically express the facts one actually has about the world
    HEURISTIC         = auto()  # reasoning processes used to solve problems are expressible in the language


# ── Automaton representation of the world (§2.4) ──────────────────────────────

@dataclass
class SubAutomaton:
    """
    paper: subautomaton — one component of a system of interacting discrete finite automata (§2.4).
    State at t+1 is a function of own state at t plus incoming signals at t.
    """
    name:     str
    state:    int                          # paper: a_i(t)
    update:   Callable[[int, list[int]], int]  # paper: A_i(a_i(t), signals...)


@dataclass
class AutomatonSystem:
    """
    paper: system S of interacting subautomata (§2.4, Fig. 1).
    Signal lines carry values derived from sending automaton's state.
    Fully deterministic given initial states and external inputs.
    """
    automata: dict[str, SubAutomaton]
    # signal_map[source_name] → function(state) → signal_value
    signal_map: dict[str, Callable[[int], int]] = field(default_factory=dict)


def step_system(sys: AutomatonSystem, external_inputs: dict[str, int]) -> dict[str, int]:
    """
    Advance all subautomata by one time step.
    paper: a_i(t+1) = A_i(a_i(t), incoming_signals_at_t)  (eq. 1 & 2 in §2.4)
    """
    signals: dict[str, int] = {
        name: fn(sys.automata[name].state) for name, fn in sys.signal_map.items()
    }
    signals.update(external_inputs)
    new_states: dict[str, int] = {}
    for name, automaton in sys.automata.items():
        incoming = list(signals.values())   # simplified: real model uses wired connections
        new_states[name] = automaton.update(automaton.state, incoming)
    return new_states


# ── Can: what a subautomaton can achieve (§2.4) ────────────────────────────────

@dataclass
class CanQuery:
    """
    paper: can(p, π, s) — 'subautomaton p can bring about condition π in situation s' (§2.4).
    Defined by constructing S^p: disconnect p's output lines and replace with external inputs.
    If any sequence of p's outputs achieves π(state), then can(p, π, s) is true.
    """
    subautomaton_name: str           # paper: p
    condition:         str           # paper: π — e.g. 'a2 is even', 'box is under bananas'
    initial_situation: str           # paper: s


class CanVariant(Enum):
    CANA = auto()  # paper: can_a — p achieves π regardless of external inputs (§2.4)
    CANB = auto()  # paper: can_b — p achieves π given knowledge of external inputs; equivalent to
                   #                asking whether *any* automaton in p's position could achieve π


# ── Situation calculus (Part 2, §3) ───────────────────────────────────────────

@dataclass
class Situation:
    """
    paper: situation — complete state of the world at an instant (Part 2).
    Situations are the central objects; fluents are functions from situations to values.
    """
    name: str   # e.g. 'S0', 'S1', or constructed by result(action, situation)


@dataclass
class Fluent:
    """
    paper: fluent — a function from situations to truth values or other values (Part 2).
    E.g., 'location(box)' is a fluent; its value depends on the situation.
    """
    name:     str
    evaluate: Callable[[Situation], object]


def result(action: str, situation: Situation) -> Situation:
    """
    paper: result(action, situation) — the situation that results from performing
    the action in the given situation (Part 2).
    The Frame Problem arises here: most fluents are unaffected by any given action.
    """
    return Situation(name=f"result({action}, {situation.name})")


# ── Reasoning program (RP) and Missouri program (MP) (§2.2) ───────────────────

@dataclass
class ReasoningProgram:
    """
    paper: RP ('reasoning program') — decides what to do by inferring in a formal
    language that a strategy will achieve its goal (§2.2).
    First discussed in McCarthy (1959) as the 'Advice Taker'.
    """
    knowledge_base:  list[str]   # paper: sentences in ω-order logic with function symbols
    current_goal:    str
    # RP is a deduction program: finds a strategy it can *prove* will achieve the goal, then executes it


@dataclass
class MissouriProgram:
    """
    paper: MP ('Missouri program', motto 'Show me') — verifies proof steps presented
    by the experimenter rather than searching for proofs itself (§2.2).
    Used as a conceptual benchmark: this paper concerns building MP that can be
    persuaded to achieve goals.
    """
    verified_steps: list[str] = field(default_factory=list)


# ── Intelligence definition (§2.1) ────────────────────────────────────────────

@dataclass
class IntelligenceDefinition:
    """
    paper: §2.1 — an entity is intelligent if:
      1. it has an adequate model of the world
      2. it can answer a wide variety of questions from that model
      3. it can obtain additional information from the external world
      4. it can perform tasks its goals demand and its physical abilities permit
    """
    has_world_model:         bool
    can_answer_from_model:   bool
    can_acquire_information: bool
    can_act_in_world:        bool

    @property
    def epistemological_part(self) -> bool:
        # paper: 'epistemological part' = representation such that solution follows from facts (§2.1)
        return self.has_world_model and self.can_answer_from_model

    @property
    def heuristic_part(self) -> bool:
        # paper: 'heuristic part' = mechanism that finds the solution; NOT the focus of this paper (§2.1)
        return self.can_acquire_information and self.can_act_in_world


# ── Key philosophical presuppositions (§2.1) ──────────────────────────────────

PRESUPPOSITIONS: list[str] = [
    "The physical world exists and contains intelligent machines called people.",
    "Information about the world is obtainable through the senses and expressible internally.",
    "Common-sense and scientific views of the world are approximately correct.",
    "Build a system that knows, rather than starting from cogito ergo sum.",
    "Construct a comprehensive philosophical system (not just fragments).",
    "Epistemology must be concrete enough to guide program construction.",
    "Free will must have an exact formal sense of 'can' compatible with determinism.",
    "Naive common-sense view must be formalised precisely enough to program.",
]
# paper: these eight presuppositions follow from undertaking to build a general AI (§2.1)


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_result_composes_situations() -> None:
    # result() constructs new situations from actions (Part 2)
    s0   = Situation("S0")
    s1   = result("pick_up_box", s0)
    assert "pick_up_box" in s1.name
    assert "S0" in s1.name


def test_example_can_variants() -> None:
    # can_a and can_b are distinct variants of the 'can' notion (§2.4)
    variants = list(CanVariant)
    assert CanVariant.CANA in variants
    assert CanVariant.CANB in variants
    assert len(variants) == 2


def test_example_automaton_deterministic() -> None:
    # Automaton system is fully deterministic given initial states and inputs (§2.4)
    auto = SubAutomaton(name="a1", state=0, update=lambda s, sigs: s + sum(sigs))
    sys  = AutomatonSystem(automata={"a1": auto})
    new  = step_system(sys, external_inputs={})
    assert isinstance(new["a1"], int)


def test_example_adequacy_levels_distinct() -> None:
    # Three distinct adequacy levels: metaphysical, epistemological, heuristic (§2.3)
    levels = list(RepresentationAdequacy)
    assert len(levels) == 3


def test_example_intelligence_two_parts() -> None:
    # Intelligence = epistemological part + heuristic part (§2.1)
    intel = IntelligenceDefinition(
        has_world_model=True, can_answer_from_model=True,
        can_acquire_information=True, can_act_in_world=True,
    )
    assert intel.epistemological_part
    assert intel.heuristic_part


def test_example_eight_presuppositions() -> None:
    # Paper lists eight presuppositions for building general AI (§2.1)
    assert len(PRESUPPOSITIONS) == 8


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal first-order axioms for situations/fluents — mathematical proofs, code adds no insight
# uncovered: frame problem formal statement — conceptual, addressed in prose; formal axioms are the substance
# uncovered: counterfactual conditionals ('if I had struck this match') — logical semantics, not data structures
# uncovered: knows predicate formalisation — modal logic semantics not well-captured in Python type system
# uncovered: strategies with loops — correctness proof in first-order logic; code doesn't illuminate the proof
# uncovered: review of philosophical logic literature (Part 4) — survey section, not a modelable contribution
