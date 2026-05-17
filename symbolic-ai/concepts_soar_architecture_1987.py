"""
Laird, Newell & Rosenbloom (1987) — "Soar: An architecture for general intelligence"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── Working Memory ─────────────────────────────────────────────────────────────
# §1.1: "The working memory is the only short-term memory in Soar."
# WM is a set of data elements (objects with attributes and values).
# Productions can only ADD to WM; the architecture removes elements when goals end.

WMElem = dict[str, Any]  # paper: "data element" — attribute-value object

@dataclass
class WorkingMemory:
    """
    Short-term, global state visible to all productions (§1.1).
    All additions are persistent until the architecture retracts them.
    """
    elements: list[WMElem] = field(default_factory=list)

    def add(self, elem: WMElem) -> None:
        self.elements.append(elem)

    def remove(self, predicate: Any) -> None:
        # paper: the architecture (not productions) removes elements
        self.elements = [e for e in self.elements if not predicate(e)]

    def match(self, conditions: dict[str, Any]) -> list[WMElem]:
        """Return elements satisfying all attribute-value conditions."""
        return [
            e for e in self.elements
            if all(e.get(k) == v for k, v in conditions.items())
        ]


# ── Production Memory (Long-Term) ─────────────────────────────────────────────
# §1: "Uniform representation of all long-term knowledge by a production system."
# All productions fire in parallel; no conflict resolution.
# Productions can only ADD data elements to working memory.

@dataclass
class Production:
    """
    Condition-action rule (§1 — production system).
    Conditions match WM elements; actions add new elements.
    """
    name:        str
    conditions:  list[dict[str, Any]]   # each dict is one WM element pattern
    actions:     list[dict[str, Any]]   # new WM elements to add when fired

    def matches(self, wm: WorkingMemory) -> bool:
        """True if all condition patterns are satisfied (§1.2.1 elaboration phase)."""
        return all(bool(wm.match(cond)) for cond in self.conditions)

    def fire(self, wm: WorkingMemory) -> None:
        """Add action elements to WM (§1 — productions can only ADD)."""
        for action in self.actions:
            wm.add(dict(action))


# ── Preference and Decision Procedure ─────────────────────────────────────────
# §1.2.2: "The decision procedure is a fixed procedure for interpreting
#          the set of accumulated preferences to determine the next action."
# Preferences are a special WM element type; they express search control knowledge.

class PreferenceType(str, Enum):
    ACCEPTABLE   = "acceptable"    # operator is a candidate
    BEST         = "best"          # operator is preferred over others
    WORST        = "worst"         # operator should be avoided
    INDIFFERENT  = "indifferent"   # tied with all others marked indifferent
    REJECT       = "reject"        # operator should not be selected
    REQUIRE      = "require"       # must select this operator

@dataclass
class Preference:
    """
    A data element expressing how Soar should behave in a problem space (§1.2.2).
    Added to WM by productions; consumed by the fixed decision procedure.
    """
    operator_id:  str
    pref_type:    PreferenceType
    value:        float = 0.0  # for numeric preferences (not in §1 original, added later)

def decision_procedure(preferences: list[Preference]) -> str | None:
    """
    Fixed architecture decision procedure (§1.2.2).
    Interprets accumulated preferences to select one operator.
    Returns selected operator_id or None (triggering an impasse).
    """
    # collect candidates
    acceptable = {p.operator_id for p in preferences if p.pref_type == PreferenceType.ACCEPTABLE}
    rejected   = {p.operator_id for p in preferences if p.pref_type == PreferenceType.REJECT}
    required   = {p.operator_id for p in preferences if p.pref_type == PreferenceType.REQUIRE}
    best       = {p.operator_id for p in preferences if p.pref_type == PreferenceType.BEST}

    candidates = acceptable - rejected
    if required:
        candidates &= required
    if not candidates:
        return None  # paper: impasse — no acceptable operator
    if best & candidates:
        candidates = best & candidates
    if len(candidates) == 1:
        return next(iter(candidates))
    return None  # paper: tie impasse — multiple equally preferred operators


# ── Problem Space ──────────────────────────────────────────────────────────────
# §1.2: "In Soar, every task of attaining a goal is formulated as finding
#        a desired state in a problem space."
# A problem space has an initial state, operators, and a goal test.

@dataclass
class State:
    """One node in the problem space (§1.2)."""
    identifier: str
    attributes: dict[str, Any] = field(default_factory=dict)

@dataclass
class Operator:
    """
    Action that moves Soar from one state to another (§1.2).
    Complex operators are implemented by sub-problem-spaces (§1 — uniform representation).
    """
    identifier: str
    name:       str

@dataclass
class ProblemSpace:
    """
    Named search space with states and operators (§1.2).
    Soar selects a problem space when beginning a goal.
    """
    name:          str
    initial_state: State
    operators:     list[Operator]
    goal_test:     Any  # callable: State -> bool


# ── Impasses and Subgoals (Universal Subgoaling) ──────────────────────────────
# §1.3: "All goals arise to cope with impasses."
# When the decision procedure fails, the architecture creates a SUBGOAL automatically.
# This is the most novel feature of Soar — 'universal subgoaling'.

class ImpasType(str, Enum):
    TIE              = "tie"           # multiple equally preferred operators
    NO_CHANGE        = "no-change"     # no operator available
    CONFLICT         = "conflict"      # conflicting preferences
    REJECTION        = "rejection"     # all operators rejected

@dataclass
class Subgoal:
    """
    Automatically created by the architecture when an impasse occurs (§1.3).
    The subgoal context includes the impasse type and the supergoal context.
    """
    impasse_type:     ImpasType
    supergoal_state:  State
    supergoal_operator: Operator | None   # None for no-change impasses
    local_wm:         WorkingMemory = field(default_factory=WorkingMemory)

    # paper: "Default knowledge for subgoals" (§1.4)
    # the architecture provides a context structure encoding the impasse
    # that productions in subgoal can inspect to decide what to do

def universal_subgoaling(
    impasse: ImpasType,
    current_state: State,
    current_operator: Operator | None,
) -> Subgoal:
    """
    Architecture-level response to any impasse: create a subgoal (§1.3).
    'Universal' because ANY decision point can become a subgoal — no special cases.
    """
    return Subgoal(
        impasse_type=impasse,
        supergoal_state=current_state,
        supergoal_operator=current_operator,
    )


# ── Chunking (Practice Learning) ──────────────────────────────────────────────
# §1.5: "Soar learns continuously by automatically and permanently caching
#        the results of its subgoals as productions."
# Chunking converts deliberate problem-solving into immediate pattern recognition.
# Named after the chunking phenomenon in human cognition (Miller 1956).

@dataclass
class Chunk:
    """
    A production created by chunking (§1.5).
    Its conditions are the supergoal WM elements that the subgoal depended on;
    its actions re-create the subgoal result without reopening the subgoal.
    """
    name:        str
    conditions:  list[dict[str, Any]]  # summarized supergoal context (§1.5.1)
    actions:     list[dict[str, Any]]  # subgoal result that the chunk recreates

    # paper: "Chunking is a limited form of practice learning." (§1.5)
    # It eliminates the impasse next time the same context arises.


def chunk_from_subgoal(
    subgoal:         Subgoal,
    result_elements: list[dict[str, Any]],
    chunk_name:      str,
) -> Chunk:
    """
    Derive a new production from a resolved subgoal (§1.5.1 — chunking mechanism).
    Back-chains from the result through WM to find which supergoal elements were needed.
    This is a stub; the real back-chaining is the key algorithmic detail.
    """
    # paper: conditions are derived by back-chaining from the result
    conditions = [{k: v} for k, v in subgoal.supergoal_state.attributes.items()]  # simplified
    return Chunk(name=chunk_name, conditions=conditions, actions=result_elements)


# ── Weak Methods ──────────────────────────────────────────────────────────────
# §2.2: "The basic problem-solving methods arise directly from knowledge of the task."
# Weak methods (generate-and-test, hill climbing, MEA, etc.) emerge from Soar's
# structure without being explicitly programmed — the architecture 'provides' them.

class WeakMethod(str, Enum):
    GENERATE_AND_TEST  = "generate-and-test"
    HILL_CLIMBING      = "hill-climbing"
    MEANS_ENDS         = "means-ends-analysis"
    ALPHA_BETA         = "alpha-beta"
    BACKTRACKING       = "backtracking"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_elaboration_and_decision() -> None:
    # Illustrates §1.2.1-1.2.2: productions fire to add preferences; decision picks operator
    wm = WorkingMemory()
    wm.add({"type": "goal", "name": "solve-puzzle"})
    p1 = Production(
        name="propose-op1",
        conditions=[{"type": "goal", "name": "solve-puzzle"}],
        actions=[{"type": "preference", "operator": "op1", "pref": "acceptable"}],
    )
    if p1.matches(wm):
        p1.fire(wm)
    prefs = [Preference("op1", PreferenceType.ACCEPTABLE)]
    selected = decision_procedure(prefs)
    assert selected == "op1"


def test_example_impasse_creates_subgoal() -> None:
    # Illustrates §1.3 universal subgoaling: tied operators → subgoal created
    state = State("s1", {"task": "eight-puzzle"})
    op_a  = Operator("op-a", "move-left")
    op_b  = Operator("op-b", "move-right")
    # Both operators preferred equally → tie impasse
    prefs = [
        Preference("op-a", PreferenceType.ACCEPTABLE),
        Preference("op-b", PreferenceType.ACCEPTABLE),
    ]
    selected = decision_procedure(prefs)
    assert selected is None  # tie — impasse
    subgoal = universal_subgoaling(ImpasType.TIE, state, None)
    assert subgoal.impasse_type == ImpasType.TIE


def test_example_chunk_creation() -> None:
    # Illustrates §1.5: after resolving a subgoal, a chunk is created
    state   = State("s1", {"task": "chess"})
    subgoal = Subgoal(ImpasType.TIE, state, None)
    result  = [{"type": "preference", "operator": "op-best", "pref": "best"}]
    chunk   = chunk_from_subgoal(subgoal, result, "chunk-1")
    assert chunk.name == "chunk-1"
    assert len(chunk.actions) == 1


def test_example_production_parallel_firing() -> None:
    # Illustrates §1: ALL matching productions fire; no conflict resolution
    wm = WorkingMemory()
    wm.add({"type": "context", "problem-space": "ps1"})
    p1 = Production("add-pref-A", [{"type": "context"}], [{"type": "pref", "op": "A"}])
    p2 = Production("add-pref-B", [{"type": "context"}], [{"type": "pref", "op": "B"}])
    # Both fire (parallel, no conflict resolution in Soar)
    for prod in [p1, p2]:
        if prod.matches(wm):
            prod.fire(wm)
    prefs = wm.match({"type": "pref"})
    assert len(prefs) == 2  # both added


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: eight-puzzle worked example (§1.2.3) — a step-by-step trace;
#            the data structures above cover the mechanism; the trace itself
#            is a numerical demonstration, not a new structural concept
# uncovered: RL-Soar expert system (§2.1) — applying Soar to a real VAX config task;
#            the architectural contribution is already captured above
# uncovered: across-trial vs within-trial transfer (§2.3.1) — empirical results
#            from chunking experiments; better grasped from the text than code
# uncovered: OPS5 implementation details — Soar is built on OPS5; the Rete
#            algorithm for efficient production matching is a separate topic
