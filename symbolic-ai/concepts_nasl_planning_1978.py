"""
McDermott (1978) — "Planning and Acting"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Callable


# ── Core thesis: problem = difficult action ───────────────────────────────────
# §2: "a problem is a difficult action."
# "Solving a problem is the construction and successful execution of a plan."
# The paper embeds problem solving inside a theory of action — problems are
# not a separate category but a special case of actions.

# ── Action taxonomy ───────────────────────────────────────────────────────────
# §2: actions span a spectrum of abstractness:
#   PRIMITIVE   — directly executable (no further decomposition needed)
#   COMPOUND    — must be reduced to sub-actions before execution
#   CONSTRAINT  — state-maintenance conditions ("Don't overcook the beans")
# The paper explicitly rejects the earlier view that problems are always
# "transform initial state to goal state."

class ActionKind(Enum):
    PRIMITIVE  = auto()   # paper: immediately executable
    COMPOUND   = auto()   # paper: requires decomposition (reduction)
    CONSTRAINT = auto()   # paper: ongoing condition, not a one-time transformation


@dataclass
class Action:
    name:        str
    kind:        ActionKind
    description: str = ""  # paper: actions may be "get b", "prevent X", "design Y"


# ── Plan ──────────────────────────────────────────────────────────────────────
# §2: a plan is a structure whose execution realizes a solution.
# Plans are not necessarily linear sequences; they can specify parallelism,
# iteration, conditionality, and scheduling choices.

@dataclass
class Plan:
    """
    A plan in McDermott's formalism.
    paper: result of reducing a problem (action) to primitive sub-actions.
    Plans include:
      - action_sequence: ordered list of steps (may include sub-plans)
      - pending conditions: constraints that must remain true during execution
    """
    steps:      list[Action]          = field(default_factory=list)
    conditions: list[str]             = field(default_factory=list)   # paper: maintenance goals
    is_partial: bool                  = True   # paper: partial plan while still being reduced


# ── Problem-solving as reduction ──────────────────────────────────────────────
# §2: "a problem solver operates by reducing problems to simpler subproblems
# repeatedly until immediately solvable (primitive) problems are reached."
# This is the reduction relation: problem → sub-problems.

ReductionRule = Callable[[Action], Optional[list[Action]]]


def reduce(action: Action, rules: list[ReductionRule]) -> Optional[list[Action]]:
    """
    Apply the first matching reduction rule to an action (§2).
    Returns a list of simpler sub-actions, or None if no rule matches.
    paper: "reducing problems to simpler subproblems"
    """
    for rule in rules:
        result = rule(action)
        if result is not None:
            return result
    return None


def solve(action: Action, rules: list[ReductionRule], depth: int = 0) -> Plan:
    """
    Recursively reduce an action until all sub-actions are primitive (§2).
    paper: "repeatedly until immediately solvable (primitive) problems are reached"
    """
    if action.kind == ActionKind.PRIMITIVE:
        return Plan(steps=[action], is_partial=False)
    sub_actions = reduce(action, rules)
    if sub_actions is None:
        # no rule found; this is an unsolvable subproblem
        return Plan(steps=[action], is_partial=True)
    combined_steps: list[Action] = []
    for sub in sub_actions:
        sub_plan = solve(sub, rules, depth + 1)
        combined_steps.extend(sub_plan.steps)
    return Plan(steps=combined_steps, is_partial=False)


# ── NASL interpreter ──────────────────────────────────────────────────────────
# §3: the NASL (NASL Action Specification Language) interpreter drives the
# problem solver using a theorem prover.
# Key design choices from §2:
#   - The choice of reduction is non-deterministic (rules provide options).
#   - Simultaneous sub-problems may be handled in parallel.
#   - Execution may be interleaved with planning (planning and acting together).
#   - Planning is shallow-deduction driven, not full logical proof.

@dataclass
class NASLState:
    """
    Internal state of the NASL interpreter (§3).
    paper: "an interpreter driven by a theorem prover which actually
    manipulates formulas of the language"
    """
    pending_actions: list[Action] = field(default_factory=list)
    world_state:     set[str]     = field(default_factory=set)   # current facts
    executed_steps:  list[Action] = field(default_factory=list)


def nasl_step(state: NASLState, rules: list[ReductionRule]) -> NASLState:
    """
    One step of the NASL interpreter (§3 sketch).
    Selects the next pending action, reduces or executes it.
    paper: "shallow deduction about evolving plans and the effects of actions"
    """
    if not state.pending_actions:
        return state
    current = state.pending_actions.pop(0)
    if current.kind == ActionKind.PRIMITIVE:
        state.executed_steps.append(current)
        # in a real system: update world_state based on current's effects
    else:
        sub_actions = reduce(current, rules)
        if sub_actions is not None:
            state.pending_actions[:0] = sub_actions  # prepend subactions
    return state


# ── Heuristic adequacy levels ─────────────────────────────────────────────────
# §1 (goals of a theory): McDermott distinguishes analytical goals:
#   power               — how many problem types can be solved?
#   analytical adequacy — can the notation express the necessary concepts?
#   heuristic adequacy  — can the system actually use those expressed facts?
#                         (weak vs. strong vs. additive; §1)
#   empirical veracity  — does it match human problem solving?
#   application independence — is the theory usable beyond the planner itself?
# The paper focuses on analytical and heuristic (additive) adequacy.

class HeuristicAdequacyLevel(Enum):
    WEAK     = "weak"      # paper: any program that embodies all the facts
    STRONG   = "strong"    # paper: accepts any fact set in the notation and uses it
    ADDITIVE = "additive"  # paper: accepts one new fact at a time; reconfigures itself

# McDermott's system aims for ADDITIVE adequacy — plans should be incrementally
# updatable without full recompilation when new knowledge is added.


# ── Blocks world actions ──────────────────────────────────────────────────────
# §3 extended treatment: McDermott uses the blocks world as the main running example.
# Actions include: PUTON(x, y), PICKUP(x), PUTDOWN(x, loc), CLEARTOP(x).
# The paper shows how planning and execution interleave in a world with feedback.

@dataclass
class BlocksWorldState:
    """
    State of the blocks world (§3).
    on[x] = what x is resting on (None if on table).
    clear[x] = whether x's top is clear.
    """
    on:    dict[str, Optional[str]]   = field(default_factory=dict)
    clear: dict[str, bool]            = field(default_factory=dict)


def can_move(block: str, state: BlocksWorldState) -> bool:
    """A block can only be moved if its top is clear (§3 precondition)."""
    return state.clear.get(block, False)


def puton(block: str, target: str, state: BlocksWorldState) -> BlocksWorldState:
    """
    Execute PUTON(block, target) on the blocks world state.
    paper: preconditions: clear(block) ∧ clear(target); effects: on(block)=target
    """
    if not can_move(block, state):
        return state   # precondition failure; real NASL would raise a plan error
    old_support = state.on.get(block)
    new_on = dict(state.on)
    new_clear = dict(state.clear)
    new_on[block] = target
    if old_support is not None:
        new_clear[old_support] = True   # old support is now clear
    new_clear[target] = False           # target is no longer clear
    return BlocksWorldState(on=new_on, clear=new_clear)


# ── Error recovery and replanning ─────────────────────────────────────────────
# §4 (limitations and extensions): McDermott discusses that plans may fail during
# execution due to unexpected world states. The NASL interpreter needs mechanisms
# for detecting failure and initiating replanning.
# The paper does not implement this fully but outlines the design requirement.

@dataclass
class PlanFailure:
    failed_action: Action
    reason: str   # paper: "errors at planning time" vs "errors at execution time" (§4)


def detect_failure(
    action: Action,
    state: BlocksWorldState,
) -> Optional[PlanFailure]:
    """
    Detect whether an action's preconditions are satisfied (§4 stub).
    Returns a PlanFailure if the action cannot be executed in the current state.
    paper: the system must handle planning errors and execution errors separately.
    """
    # full implementation would check each precondition against state
    return None


# ── Scheduling and simultaneous subproblems ───────────────────────────────────
# §2 design question 3: "How are simultaneous sub-problems handled?"
# paper: the NASL interpreter can in principle handle parallel execution of
# non-interfering subplans, though the paper notes this requires care around
# shared resources and interacting effects.

@dataclass
class ParallelPlan:
    """
    A plan with parallel branches (§2 design question 3).
    Sequential plans are a special case with one branch.
    """
    branches: list[Plan]   # paper: simultaneous subproblems; non-interfering branches


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_problem_as_action() -> None:
    # §2: "a problem is a difficult action" — even game-playing or designing circuits
    # is modeled as an action in McDermott's framework.
    move_disks = Action("move-hanoi-disks", ActionKind.COMPOUND,
                        "Move disks from peg A to peg C one at a time")
    _ = move_disks  # would be reduced to a recursive plan via Hanoi rules


def test_example_nasl_reduction() -> None:
    # §2: solve a compound action by reducing it to primitives.
    def pickup_rule(action: Action) -> Optional[list[Action]]:
        if action.name.startswith("pickup"):
            block = action.name.split("-")[-1]
            return [
                Action(f"approach-{block}", ActionKind.PRIMITIVE),
                Action(f"grasp-{block}", ActionKind.PRIMITIVE),
                Action(f"lift-{block}", ActionKind.PRIMITIVE),
            ]
        return None
    pickup_a = Action("pickup-A", ActionKind.COMPOUND)
    plan = solve(pickup_a, [pickup_rule])
    assert all(s.kind == ActionKind.PRIMITIVE for s in plan.steps)
    assert len(plan.steps) == 3


def test_example_blocks_world_puton() -> None:
    # §3: simulate PUTON(A, B) in blocks world.
    state = BlocksWorldState(
        on={"A": None, "B": None, "C": "A"},   # C is on A; A and B on table
        clear={"A": False, "B": True, "C": True},
    )
    # can't move A because C is on it
    assert not can_move("A", state)
    # can move C
    assert can_move("C", state)
    new_state = puton("C", "B", state)   # put C on B; now A is clear
    assert new_state.clear.get("A") is True
    assert new_state.on.get("C") == "B"


def test_example_heuristic_adequacy() -> None:
    # §1: the three levels of heuristic adequacy are conceptual, not computable.
    # Verify the enumeration exists and models the distinction.
    assert HeuristicAdequacyLevel.ADDITIVE.value == "additive"
    # additive > strong > weak in expressiveness (§1 hierarchy)


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: NASL language syntax — §3 defines a formal notation for describing
#            plans and their types; the full language spec requires a parser and
#            interpreter that would dwarf the conceptual content
# uncovered: theorem prover integration — §3 specifies that NASL is driven by a
#            theorem prover for deciding which reductions apply; the paper does not
#            specify which prover, leaving the deduction engine as a black box
# uncovered: temporal logic for plan sequencing — §2 mentions that actions are
#            events with start/end times and causal relationships; the full temporal
#            formalism is referenced but not developed within the paper
# uncovered: resource scheduling — §2 question 3 (simultaneous subproblems) is noted
#            as requiring future work; no algorithm for scheduling parallel branches
#            is given
