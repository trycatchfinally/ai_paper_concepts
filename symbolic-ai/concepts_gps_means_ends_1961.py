"""
Allen Newell and Herbert A. Simon (1961) — "GPS, a Program that Simulates Human Thought"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Symbolic Expressions and Operators ────────────────────────────────────────
# The paper's running example is symbolic logic.
# Expressions contain letters connected by "dots" (AND), "wedges" (OR),
# "horseshoes" (IMPLIES), and "tildes" (NOT).
# Twelve transformation rules each map expressions of one form to another.
# (§ An Experimental Situation, Fig. 1)

Expression = str   # e.g. "(R·~P)·(~Q⊃~P)" — symbolic logic formula

@dataclass
class Operator:
    """
    A transformation rule applicable to an expression.
    Paper: "twelve rules for manipulating expressions" — transformations at the
    tails of arrows can be applied to produce expressions at the heads. (§ Fig. 1)
    Double-headed arrows indicate the rule applies in both directions.
    """
    name:       str
    reversible: bool    # paper: "double arrows indicate transformations in either direction"

    def applies_to(self, expr: Expression) -> bool:
        """Stub: real check requires pattern matching on expression structure."""
        return True

    def apply(self, expr: Expression) -> Expression:
        """Stub: produces transformed expression."""
        return expr   # placeholder

# ── Difference and Difference Table ──────────────────────────────────────────
# GPS's central mechanism: measure the difference between the current state
# and the goal, then select an operator that reduces that difference.
# "GPS embodies the heuristic of means-ends analysis."
# Paper defines a table: (type of difference) → (operators relevant to reducing it)

DifferenceType = str   # e.g. "sign_difference", "main_connective", "position_of_terms"

@dataclass
class DifferenceTable:
    """
    Maps each difference type to an ordered list of operators that can reduce it.
    Paper: the table is the core of GPS's task-independent heuristic knowledge.
    (Referenced throughout §GPS and the human-thought comparison sections)
    """
    entries: dict[DifferenceType, list[Operator]] = field(default_factory=dict)

    def operators_for(self, diff: DifferenceType) -> list[Operator]:
        return self.entries.get(diff, [])

# ── Means-Ends Analysis ───────────────────────────────────────────────────────
# "GPS ... attempts to identify differences between the current situation and
#  a goal situation, and to apply an operator selected from a table of
#  'relevant operators' to reduce this difference." (implicit throughout §)
# The GPS problem-solving cycle:
#   1. Compare current to goal → find most important difference
#   2. Find an operator relevant to reducing that difference
#   3. If operator can't apply directly, create subgoal: transform current
#      expression so the operator can apply
#   4. Apply operator; get new expression; repeat

@dataclass
class Goal:
    """
    Paper identifies three types of goal that GPS generates:
      - Transform goal:  transform object A into object B
      - Reduce goal:     reduce a specific difference between A and B
      - Apply goal:      apply operator Q to object A
    (§ GPS structure, implicit in the protocol analysis)
    """
    kind:       str           # "transform" | "reduce" | "apply"
    current:    Expression
    target:     Optional[Expression] = None
    difference: Optional[DifferenceType] = None
    operator:   Optional[Operator] = None

@dataclass
class GPSState:
    """Working state of a GPS run: a stack of goals and the list of derived expressions."""
    goal_stack:   list[Goal]       = field(default_factory=list)
    expressions:  list[Expression] = field(default_factory=list)
    history:      list[str]        = field(default_factory=list)   # rule names applied

    def push(self, goal: Goal) -> None:
        self.goal_stack.append(goal)

    def pop(self) -> Goal:
        return self.goal_stack.pop()

def detect_difference(
    current: Expression,
    goal:    Expression,
) -> Optional[DifferenceType]:
    """
    Compare current to goal expression and return the most salient difference.
    Paper: differences ordered by importance; GPS works on the most important
    difference first. (§ GPS means-ends analysis)
    Stub: real implementation requires structural comparison.
    """
    if current == goal:
        return None
    # In the paper's logic domain, differences include:
    # "sign difference" (tilde placement), "main connective" (·  vs ∨),
    # "position of terms", "extra terms", etc.
    return "sign_difference"   # placeholder

def gps_transform(
    start:  Expression,
    target: Expression,
    table:  DifferenceTable,
    ops:    list[Operator],
    depth_limit: int = 10,
) -> Optional[list[str]]:
    """
    GPS's transform-goal procedure (recursive means-ends analysis).
    Returns the list of operator names that transform start into target,
    or None if no path found within depth_limit.

    Paper: "it finds the most important difference, then looks for an operator
    relevant to reducing that difference. If the operator cannot be applied,
    GPS sets up a subgoal to modify the situation so it can be applied.
    If successful, it applies the operator and starts over." (§ GPS)
    """
    if depth_limit == 0:
        return None

    state = GPSState(expressions=[start])
    state.push(Goal(kind="transform", current=start, target=target))
    solution: list[str] = []

    # Simplified single-step illustration; real GPS is recursive:
    diff = detect_difference(start, target)
    if diff is None:
        return []   # already at goal

    relevant_ops = table.operators_for(diff)
    for op in relevant_ops:
        if op.applies_to(start):
            new_expr = op.apply(start)
            solution.append(op.name)
            # recurse: set new subgoal to transform new_expr to target
            sub = gps_transform(new_expr, target, table, ops, depth_limit - 1)
            if sub is not None:
                return solution + sub
    return None   # no operator reduced the difference

# ── Protocol Analysis and Theory Validation ───────────────────────────────────
# A key contribution of the paper is comparing GPS's symbolic execution trace
# to human "think-aloud" protocol transcripts.
# Paper: "we can describe the protocol as a sequence of goals and operators
#  that were active at each moment." (§ Comparison with the protocol)
# The theory is validated if GPS's goal sequence matches the human's.

@dataclass
class ProtocolStep:
    """
    One step from a human think-aloud protocol transcript.
    Paper: experimenter writes each applied rule and the resulting expression
    on the blackboard, alongside the subject's verbal commentary. (§)
    """
    expression:  Expression
    rule_applied: Optional[str]
    comment:     str    # subject's verbalization

@dataclass
class GPSTrace:
    """
    GPS's execution trace for comparison with the human protocol.
    Paper: GPS generates a sequence of goals and sub-goals that should
    correspond to the human's problem-solving steps.
    """
    goals:      list[Goal]    = field(default_factory=list)
    steps:      list[str]     = field(default_factory=list)   # operator names applied

def compare_traces(
    gps_trace:    GPSTrace,
    human_trace:  list[ProtocolStep],
) -> float:
    """
    Measure correspondence between GPS and human traces.
    Paper: "where there are discrepancies we have noted them and have tried
    to understand the reasons for them." (§ Comparison)
    Returns fraction of GPS steps that match human steps (simplified).
    """
    gps_ops   = gps_trace.steps
    human_ops = [s.rule_applied for s in human_trace if s.rule_applied is not None]
    if not gps_ops:
        return 0.0
    matches = sum(1 for g, h in zip(gps_ops, human_ops) if g == h)
    return matches / max(len(gps_ops), len(human_ops))

# ── Psychology Framing ────────────────────────────────────────────────────────
# Paper situates GPS between Associationism and Gestalt psychology (§ intro):
# - Associationism: atoms linked by contiguity; no task direction
# - Wurzburg school: introduced the "task" (Aufgabe) as a direction-giver
# - Behaviorism / Gestalt: divergent reactions
# GPS resolves the tension: it is a mechanistic system (like Associationism)
# that is directed by goal structure (like Gestalt / Wurzburg).

@dataclass
class PsychologicalSchool:
    """Sketch of the theoretical landscape GPS is positioned within."""
    name:          str
    key_assumption: str

ASSOCIATIONISM = PsychologicalSchool(
    name="Associationism",
    key_assumption="fixed laws of contiguity; no internal task direction"
)
WURZBURG = PsychologicalSchool(
    name="Wurzburg",
    key_assumption="task (Aufgabe) gives direction to thought"
)
GPS_THEORY = PsychologicalSchool(
    name="GPS / information-processing theory",
    key_assumption="mechanistic symbol manipulation directed by explicit goal structure"
)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_difference_detection() -> None:
    # Two identical expressions have no difference.
    expr = "(R·~P)·(~Q⊃~P)"
    assert detect_difference(expr, expr) is None

def test_example_difference_detected() -> None:
    # Different expressions yield a non-None difference type.
    diff = detect_difference("(R·~P)", "~(~R∨P)")
    assert diff is not None

def test_example_gps_trivial() -> None:
    # If start == target, GPS returns empty plan immediately.
    table = DifferenceTable()
    result = gps_transform("P·Q", "P·Q", table, ops=[])
    assert result == []

def test_example_operator_application() -> None:
    # An operator that always applies produces a (stub) transformed expression.
    op = Operator(name="double_negation", reversible=True)
    assert op.applies_to("~~P")
    result = op.apply("~~P")
    assert isinstance(result, str)

def test_example_protocol_comparison() -> None:
    # Full match between GPS and human trace → score of 1.0.
    trace = GPSTrace(steps=["rule_8", "rule_6"])
    human = [
        ProtocolStep("expr1", "rule_8", "I'll try rule 8"),
        ProtocolStep("expr2", "rule_6", "now rule 6"),
    ]
    score = compare_traces(trace, human)
    assert score == 1.0

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full twelve-rule logic table (Fig. 1) — domain rules, not the GPS mechanism
# uncovered: detailed human protocol transcript — empirical data, not an algorithm
# uncovered: recursive goal stack execution in full — depth/ordering logic is stubbed above
# uncovered: GPS vs. LT (Logic Theorist) distinction — historical context, code adds no insight
# uncovered: Aufgabe / set-of-subject notions — psychological theory, not computational
