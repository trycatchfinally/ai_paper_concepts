"""
Chapman (1987) — "Planning for Conjunctive Goals"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional


# ── Elements: variables and constants ────────────────────────────────────────
# §2.1: "Elements can be variables or constants; there are infinitely many of each."
# Variables can be bound to constants via codesignation constraints.

@dataclass(frozen=True)
class Element:
    name: str
    is_variable: bool   # paper: variables vs. constants; distinct constants never codesignate

UNBOUND = "_"   # sentinel representing an unbound variable element


# ── Proposition ───────────────────────────────────────────────────────────────
# §2.1: "Propositions have a content, which is a tuple of elements, and can be
# negated or not. All propositions are function-free atomic."
# Two propositions are negations of each other if one is negated, the other is not,
# and they have the same content (up to codesignation).

@dataclass(frozen=True)
class Proposition:
    content: tuple[Element, ...]   # paper: tuple of elements
    negated: bool = False

    def negate(self) -> Proposition:
        return Proposition(self.content, not self.negated)

    def __str__(self) -> str:
        prefix = "~" if self.negated else ""
        args = ",".join(e.name for e in self.content)
        return f"{prefix}({args})"


# ── Codesignation constraints ─────────────────────────────────────────────────
# §2.1: "Codesignation is an equivalence relation on variables and constants."
# A codesignation constraint forces two elements to refer to the same object.
# A non-codesignation constraint forces them to refer to different objects.

@dataclass
class CodesignationConstraints:
    """
    §2.1: set of codesignation (=) and non-codesignation (≠) requirements.
    Unification of two propositions adds codesignation constraints on their elements.
    """
    must_eq:  list[tuple[str, str]] = field(default_factory=list)  # paper: x codesiginates with y
    must_neq: list[tuple[str, str]] = field(default_factory=list)  # paper: x does NOT codesignate


def possibly_codesignate(
    p1: Proposition,
    p2: Proposition,
    constraints: CodesignationConstraints,
) -> bool:
    """
    §2.1: two propositions possibly codesignate if there exists some completion
    of the current constraints that makes them codesignate.
    Simplified check: same length, same negation polarity, no must_neq conflict.
    """
    if p1.negated != p2.negated:
        return False
    if len(p1.content) != len(p2.content):
        return False
    for e1, e2 in zip(p1.content, p2.content):
        if (e1.name, e2.name) in constraints.must_neq:
            return False
    return True


def necessarily_codesignate(
    p1: Proposition,
    p2: Proposition,
    constraints: CodesignationConstraints,
) -> bool:
    """
    §2.1: two propositions necessarily codesignate if they codesignate in all
    completions of the incomplete plan — i.e., every element pair is must_eq.
    """
    if p1.negated != p2.negated:
        return False
    if len(p1.content) != len(p2.content):
        return False
    for e1, e2 in zip(p1.content, p2.content):
        if e1.name == e2.name:
            continue   # same constant/variable name, trivially codesignating
        if (e1.name, e2.name) not in constraints.must_eq and \
           (e2.name, e1.name) not in constraints.must_eq:
            return False
    return True


# ── Temporal constraints ──────────────────────────────────────────────────────
# §2.1: "A temporal constraint is a requirement that one step be before another."
# A set of temporal constraints defines a partial order on steps.
# A completion of temporal constraints is any total order consistent with the partial order.

@dataclass
class TemporalConstraints:
    """
    §2.1: partial order on steps as a set of (before, after) pairs.
    paper: "step sCt implies sOt" in any completion O.
    """
    before: list[tuple[int, int]] = field(default_factory=list)  # (step_a, step_b): a precedes b

    def add(self, a: int, b: int) -> None:
        self.before.append((a, b))

    def is_before(self, a: int, b: int) -> bool:
        """Check whether a necessarily precedes b (direct constraint only; no transitive closure)."""
        return (a, b) in self.before

    def possibly_before(self, a: int, b: int) -> bool:
        """
        §2.1: a possibly precedes b if it is not necessarily the case that b precedes a.
        paper: "possibly p" = true in some completion.
        """
        return not self.is_before(b, a)


# ── Step ──────────────────────────────────────────────────────────────────────
# §2.1: "A step has a finite set of preconditions [...] and finitely many postconditions."
# Steps correspond to actions; they are instances of operators.

@dataclass(frozen=True)
class Step:
    step_id:        int
    name:           str
    preconditions:  frozenset[Proposition]   # paper: must be true in input situation
    postconditions: frozenset[Proposition]   # paper: guaranteed true in output situation


INITIAL_STEP_ID = 0   # paper: "start" step whose effects encode initial conditions
GOAL_STEP_ID    = -1  # paper: "goal" step whose preconditions encode the goals


# ── Incomplete plan ───────────────────────────────────────────────────────────
# §2.1: "TWEAK has at all times an incomplete plan, which is a partial specification
# of a plan that may solve the problem."
# An incomplete plan can be completed in many ways depending on which constraints are added.

@dataclass
class IncompletePlan:
    """
    §2.1: an incomplete plan consisting of:
      - steps (instantiated operators)
      - temporal constraints (partial order on steps)
      - codesignation constraints (variable bindings)
    """
    steps:      list[Step]                  = field(default_factory=list)
    temporal:   TemporalConstraints         = field(default_factory=TemporalConstraints)
    codesign:   CodesignationConstraints    = field(default_factory=CodesignationConstraints)
    is_consistent: bool = True   # paper: False means no valid completion exists (backtrack)


# ── Modal truth criterion (White Knight lemma) ────────────────────────────────
# §2.1: the core algorithmic insight of TWEAK.
# "A proposition is 'necessarily true' in a situation if it is asserted in
# that situation in every completion."
# Key theorem (§2.1): p is necessarily true in the input situation of step S iff
#   there exists a step A that necessarily asserts p and necessarily precedes S,
#   and there is no step B that possibly denies p and possibly occurs between A and S.
# This is polynomial-time to check (vs. exponential if enumerating all completions).

def necessarily_true_before(
    prop: Proposition,
    before_step: int,
    plan: IncompletePlan,
) -> bool:
    """
    §2.1 Modal truth criterion: check whether prop is necessarily true in the
    input situation of before_step.
    Simplified: find a step that necessarily asserts prop and necessarily precedes before_step,
    with no intervening step that possibly denies prop.
    """
    for step in plan.steps:
        # check if step necessarily asserts prop
        asserts = any(
            necessarily_codesignate(pc, prop, plan.codesign)
            for pc in step.postconditions
            if not pc.negated
        )
        if not asserts:
            continue
        # check if step necessarily precedes before_step
        if not plan.temporal.is_before(step.step_id, before_step):
            continue
        # check whether any other step possibly denies prop between step and before_step
        possible_threat = False
        for threat in plan.steps:
            if threat.step_id == step.step_id:
                continue
            # threat possibly denies prop
            denies = any(
                possibly_codesignate(pc, prop.negate(), plan.codesign)
                for pc in threat.postconditions
                if pc.negated
            )
            if not denies:
                continue
            # threat possibly between step and before_step
            between = (
                plan.temporal.possibly_before(step.step_id, threat.step_id)
                and plan.temporal.possibly_before(threat.step_id, before_step)
            )
            if between:
                possible_threat = True
                break
        if not possible_threat:
            return True
    return False


# ── TWEAK's two operations for making a plan achieve a goal ──────────────────
# §2.2 (nondeterministic procedure): to make plan P achieve goal G at step S,
# TWEAK nondeterministically chooses one of:
#  1. Promote: find an existing step that possibly asserts G, constrain it to
#     necessarily assert G and necessarily precede S (and protect from threats).
#  2. Add: add a new step to the plan that achieves G.
# If neither can be done without inconsistency, backtrack.

@dataclass
class OpenCondition:
    """§2.2: a precondition of some step that is not yet necessarily true."""
    step_id:   int
    condition: Proposition


def find_open_conditions(plan: IncompletePlan) -> list[OpenCondition]:
    """
    §2.2: collect all step preconditions that are not yet necessarily true.
    These are the subgoals TWEAK must achieve.
    """
    open_conditions: list[OpenCondition] = []
    for step in plan.steps:
        for pre in step.preconditions:
            if not necessarily_true_before(pre, step.step_id, plan):
                open_conditions.append(OpenCondition(step.step_id, pre))
    return open_conditions


# ── Threat ────────────────────────────────────────────────────────────────────
# §2.2: a "threat" is a step that possibly denies a condition that another step
# relies on. Threats must be resolved by either:
#   - Demotion: order the threat before the step that established the condition.
#   - Promotion: order the threat after the step that needs the condition.
#   - Separation: constrain variables so the threat does not actually deny the condition.

@dataclass
class Threat:
    """§2.2: a step that might interfere with an established causal relationship."""
    threatening_step: int   # paper: the step that might deny the condition
    condition:        Proposition
    protected_step:   int   # paper: the step that needs the condition to be true


# ── TWEAK control structure ───────────────────────────────────────────────────
# §2.3: TWEAK's top-level algorithm:
#   1. Find all open conditions.
#   2. If none, halt with success.
#   3. Choose an open condition and apply the nondeterministic achieve procedure.
#   4. If the plan becomes inconsistent, backtrack.
# Completeness proof: any solvable problem will be found (§2.3 / Appendix A).

def tweak_step(plan: IncompletePlan) -> Optional[IncompletePlan]:
    """
    §2.3: one step of TWEAK's control loop.
    Returns the updated plan if progress was made, or None if backtracking is needed.
    This is a structural sketch; the actual nondeterminism requires search.
    """
    open_conditions = find_open_conditions(plan)
    if not open_conditions:
        return plan   # plan is complete (§2.3: "halt and return solution")
    # nondeterministically select one open condition to work on (§2.3)
    oc = open_conditions[0]
    # attempt to achieve oc.condition at oc.step_id by promotion or new-step addition
    # (nondeterminism: backtracking search explores all choices)
    _ = oc
    return plan   # simplified: return unchanged plan (would need full search tree)


# ── Correctness and completeness ──────────────────────────────────────────────
# §2.3 / Appendix A: Chapman proves TWEAK correct (only produces valid plans)
# and complete (finds a plan if one exists). These proofs rest on the modal truth
# criterion (§2.1) being polynomial to evaluate.

# ── Complexity barriers ───────────────────────────────────────────────────────
# §3.2: the paper proves that general planning with expressive action representations
# (beyond add/delete lists) is PSPACE-hard. The add/delete-list restriction is
# not just pragmatic — removing it makes even plan-existence undecidable in some cases.

# Key theorem (§3.2.1): planning with conditional effects is PSPACE-complete.
# Key theorem (§3.2.3): planning with disjunctive preconditions is NP-hard.


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_sussman_anomaly() -> None:
    # §1.1 / §2.4: TWEAK solves the Sussman anomaly via nonlinear planning.
    # Initial: c on a, a and b on table; goal: a on b, b on c.
    # TWEAK starts with an empty partial plan and adds steps to achieve goals
    # without committing to an order until conflicts force it.
    v_x = Element("x", is_variable=True)
    c_a = Element("a", is_variable=False)
    c_b = Element("b", is_variable=False)
    c_c = Element("c", is_variable=False)
    on_a_b = Proposition((c_a, c_b))   # goal: (on a b)
    on_b_c = Proposition((c_b, c_c))   # goal: (on b c)
    _ = on_a_b, on_b_c, v_x   # would feed into TWEAK's open condition processing


def test_example_codesignation_constraint() -> None:
    # §2.1: constraint that two elements must not codesignate (separation constraint).
    e1 = Element("x", is_variable=True)
    e2 = Element("B", is_variable=False)  # constant
    e3 = Element("y", is_variable=True)
    p1 = Proposition((e1, e2))
    p2 = Proposition((e3, e2))
    cs = CodesignationConstraints(must_neq=[("x", "y")])
    # p1 and p2 share content element e2 but differ on e1 vs e3 which are must_neq
    assert not possibly_codesignate(p1, p2, cs)


def test_example_temporal_constraint() -> None:
    # §2.1: verify partial order semantics.
    tc = TemporalConstraints()
    tc.add(1, 2)   # step 1 must precede step 2
    tc.add(2, 3)   # step 2 must precede step 3
    assert tc.is_before(1, 2)
    assert tc.is_before(2, 3)
    assert not tc.is_before(1, 3)   # transitive closure NOT computed here
    assert tc.possibly_before(1, 3)   # 3 does not necessarily precede 1


def test_example_modal_truth_breakfast() -> None:
    # §2.1 (Fig. 2): breakfast plan — get milk, get cereal, pour milk on cereal.
    # After (get milk) necessarily asserts (here milk); this should be true at (pour milk).
    e_milk = Element("milk", is_variable=False)
    here_milk = Proposition((e_milk,))   # (here milk)
    # minimal plan fragment
    plan = IncompletePlan(
        steps=[
            Step(1, "get-milk",  frozenset(), frozenset([here_milk])),
            Step(2, "pour-milk", frozenset([here_milk]), frozenset()),
        ]
    )
    plan.temporal.add(1, 2)
    # here_milk should be necessarily true before step 2 (no threats in this fragment)
    result = necessarily_true_before(here_milk, 2, plan)
    assert result


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full TWEAK completeness proof (Appendix A) — the proof uses induction
#            on plan size; the structure is mathematical and not illuminated by code
# uncovered: modal truth criterion for disjunctive cases (§3.2.3) — extends the
#            polynomial criterion but requires solving NP-hard problems in the general case
# uncovered: comparison with NOAH and INTERPLAN (§3.1) — Chapman shows all prior
#            nonlinear planners are special cases of TWEAK; this is an analytical
#            equivalence argument, not an algorithmic contribution
# uncovered: Skolem function and infinite constants (§3.2.3) — why TWEAK requires
#            infinitely many variables/constants; relates to incompleteness under
#            bounded domains; mathematical not algorithmic
